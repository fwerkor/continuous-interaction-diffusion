from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from inspect import signature
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from cid.contracts import (
    ArgumentDescriptor,
    FreshnessDemand,
    SourceDescriptor,
)
from cid.data import (
    DISPLAY_UNKNOWN_MARKER,
    ThoughtTarget,
    TrajectoryExample,
    TrajectoryExampleIndex,
    is_conditioned_thought_fixture,
    is_display_process_status,
    load_indexed_jsonl,
    training_transition_source_steps,
)
from cid.defaults import (
    DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
    DEFAULT_DISPLAY_REVISION_FRACTION,
    DEFAULT_DISPLAY_REVISION_MARGIN,
)
from cid.grounding import (
    STRONG_LINK_RELATIONS,
    AnchorKind,
    LinkRelation,
    ObjectKind,
    ObjectRef,
)
from cid.lifecycle import (
    MODELED_LIFECYCLES,
    LifecycleTransitionController,
    LifecycleTransitionSignals,
)
from cid.model.allocation import (
    DEFAULT_MAX_ALLOCATIONS_PER_STEP,
    prefix_allocation_mask,
)
from cid.model.diffusion import (
    CIDDiffusionScheduler,
    DisplayCorruption,
    denoising_noise_level,
    denoising_reveal_fraction,
)
from cid.model.display_revision import DisplayRevisionController
from cid.model.encoding import (
    ILLaDATextEncoder,
    canonical_fact_text,
    canonical_percept_text,
    stable_text,
)
from cid.model.illada import ILLaDACIDAdapter
from cid.model.lfm_native import LFMNativeDisplayDecoder
from cid.model.loading import (
    backbone_identity_matches,
    tokenizer_identity_matches,
    tokenizer_source_identity,
)
from cid.model.losses import CIDLoss, CIDTargets, cid_loss
from cid.model.materialize import (
    ArgumentCandidate,
    CIDMaterializer,
    CIDMaterializerConfig,
    ClosedWorldMaterializationCatalog,
    RevisionAction,
)
from cid.model.native_engine import cuda_engine, native_engine
from cid.model.native_need_route import NativeNeedRouteIndex
from cid.model.native_reference import corrupt_native_reference
from cid.model.native_revision_course import NativeRevisionCourse
from cid.model.tensors import (
    CIDTensorBatch,
    CIDTensorOutput,
    build_percept_routing_masks,
    live_slot_occupancy,
)
from cid.reclamation import retired_reclamation_candidates
from cid.runtime.bindings import canonical_work_key
from cid.state import (
    CellLifecycle,
    CognitiveCell,
    CognitiveField,
    CognitiveRole,
    DisplayCanvas,
)


@torch.no_grad()
def _gradient_total_norm(gradients: tuple[Tensor, ...]) -> Tensor:
    """L2 norm including all parameter gradients, also on supported older PyTorch."""
    native = getattr(torch.nn.utils, "get_total_norm", None)
    if native is not None:
        return native(gradients)
    if not gradients:
        return torch.tensor(0.0)
    device = gradients[0].device
    norms = torch.stack(
        tuple(torch.linalg.vector_norm(gradient.detach(), 2).to(device) for gradient in gradients)
    )
    return torch.linalg.vector_norm(norms, 2)


@torch.no_grad()
def _clip_gradients_with_total_norm(
    parameters: tuple[torch.nn.Parameter, ...], max_norm: float, gradient_norm: Tensor,
) -> None:
    """Clip using the previously verified norm, avoiding a second reduction."""
    native = getattr(torch.nn.utils, "clip_grads_with_norm_", None)
    if native is not None:
        native(parameters, max_norm, gradient_norm)
        return
    coefficient = (max_norm / (gradient_norm + 1e-6)).clamp(max=1.0)
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(coefficient.to(parameter.grad.device))


def _adapter_config_matches(saved: dict[str, Any], config: Any) -> bool:
    return {
        "backbone_protocol": "cid", "thought_tokens": 0,
        "ordered_preserve_backbone_dtype": False, **saved,
    } == asdict(config)

CID_NEURAL_CONTRACT_VERSION = 6
# Bump independently of neural geometry when teacher labels/loss semantics change.
CID_SUPERVISION_CONTRACT_VERSION = 4
STAGE_B_SEMANTIC_SNAPSHOT_FILENAME = "semantic-embedding.pt"
_PORTABLE_LENGTH_BAND_SIZE = 64


class CIDRolloutRecoveryError(ValueError):
    """A closed-loop model state cannot be reconciled with the teacher under runtime limits."""


def _validate_tokenizer_identity(saved_identity: object, tokenizer: Any | None) -> None:
    if saved_identity is None:
        return
    if tokenizer is None:
        raise ValueError("checkpoint tokenizer identity requires the tokenizer used for loading")
    if not tokenizer_identity_matches(tokenizer, saved_identity):
        raise ValueError("checkpoint tokenizer identity does not match the current tokenizer")


def _distributed_all_true(value: bool, *, device: torch.device) -> bool:
    """Return true only when every distributed rank reports true."""

    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return bool(value)
    flag = torch.tensor(int(value), device=device, dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _trainer_frozen_semantic_snapshot(trainer: Any) -> dict[str, Any] | None:
    tensorizer = getattr(trainer, "tensorizer", None)
    encoder = getattr(tensorizer, "text_encoder", None)
    if not isinstance(encoder, ILLaDATextEncoder) or not encoder.is_frozen_snapshot:
        return None
    return encoder.frozen_snapshot_state()


def _semantic_snapshot_metadata(state: Mapping[str, Any]) -> dict[str, Any]:
    weight = state.get("weight")
    if not isinstance(weight, Tensor) or weight.ndim != 2:
        raise ValueError("frozen semantic embedding snapshot weight is invalid")
    return {
        "file": STAGE_B_SEMANTIC_SNAPSHOT_FILENAME,
        "format_version": int(state["format_version"]),
        "encoding_version": int(state["encoding_version"]),
        "pooling_mode": str(state["pooling_mode"]),
        "d_model": int(state["d_model"]),
        "vocab_size": int(weight.shape[0]),
        "semantic_noise_scale": float(state["semantic_noise_scale"]),
        "dtype": str(weight.dtype),
    }


@dataclass(slots=True)
class CIDTrainingStep:
    example_id: str
    source_step: int
    target_step: int
    supervision_step: int
    diffusion_step: int
    next_diffusion_step: int
    batch: CIDTensorBatch
    targets: CIDTargets
    promoted_fact_texts: tuple[str, ...] = ()
    observed_binding_ids: tuple[str, ...] = ()
    binding_observation_steps: tuple[tuple[str, int], ...] = ()
    replay_observation_steps: tuple[tuple[str, int], ...] = ()
    terminal_validated_binding_ids: tuple[str, ...] = ()
    input_binding_routes: tuple[CIDRolloutBindingRoute, ...] = ()
    input_runtime_cell_ids: tuple[str | None, ...] = ()
    input_next_cell_serial: int = 0
    input_retired_at: tuple[tuple[str, int], ...] = ()
    display_revision_controller: DisplayRevisionController | None = None


@dataclass(slots=True)
class CIDTrainingBatch:
    example_ids: tuple[str, ...]
    source_steps: tuple[int, ...]
    target_steps: tuple[int, ...]
    batch: CIDTensorBatch
    targets: CIDTargets


@dataclass(frozen=True, slots=True)
class CIDRolloutBindingRoute:
    """Runtime-decoded binding state carried across one detached transition."""

    need_id: str
    target_cells: tuple[ObjectRef, ...]
    target_display: tuple[ObjectRef, ...]
    freshness: FreshnessDemand = FreshnessDemand.ONCE
    runtime_active: bool = True
    source: str = ""
    work_key: str = ""
    replay_binding_id: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CIDRolloutState:
    """Detached model/runtime state consumed by a later rollout transition."""

    thought_semantic: Tensor
    role_features: Tensor
    uncertainty: Tensor
    lifecycle_features: Tensor
    slot_occupancy: Tensor
    local_noise: Tensor
    display_ids: Tensor
    thought_ids: Tensor | None = None
    runtime_cell_ids: tuple[str | None, ...] = ()
    next_cell_serial: int = 0
    display_noise_level: float = 1.0
    diffusion_step: int | None = None
    active_binding_ids: tuple[str, ...] = ()
    executable_binding_ids: tuple[str, ...] = ()
    binding_routes: tuple[CIDRolloutBindingRoute, ...] = ()
    binding_observation_steps: tuple[tuple[str, int], ...] = ()
    replay_observation_steps: tuple[tuple[str, int], ...] = ()
    terminal_validated_binding_ids: tuple[str, ...] = ()
    promoted_fact_texts: tuple[str, ...] = ()
    retired_at: tuple[tuple[str, int], ...] = ()
    equilibrium: bool = False
    converged: bool = False
    quiescent: bool = False
    terminal: bool = False
    display_revision_controller: DisplayRevisionController | None = None


@dataclass(frozen=True, slots=True)
class _TeacherRuntimeTransition:
    current: tuple[ThoughtTarget, ...]
    target: tuple[ThoughtTarget, ...]
    target_output_slots: Mapping[str, int]
    input_runtime_cell_ids: tuple[str | None, ...]
    input_next_cell_serial: int
    input_retired_at: tuple[tuple[str, int], ...]
    runtime_ids_by_teacher: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _TrainingTargetControl:
    occupancy: tuple[bool, ...]
    noise_level: tuple[float, ...]
    state_noise: tuple[float, ...]
    lifecycle_indices: tuple[int, ...]
    lifecycle_present: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class CIDRolloutWindow:
    example: TrajectoryExample | TrajectoryExampleIndex
    source_steps: tuple[int, ...]
    loss_weight: float = 1.0
    is_padding: bool = False
    is_language_sft: bool = False
    native_revision_course: bool = False
    native_need_route: bool = False

    def __post_init__(self) -> None:
        if not self.source_steps:
            raise ValueError("rollout window requires at least one transition")
        if (self.native_revision_course or self.native_need_route) and (
            len(self.source_steps) != 1 or self.is_language_sft
            or self.native_revision_course and self.native_need_route
        ):
            raise ValueError("native revision course exposure must be a one-step CID window")
        if not math.isfinite(self.loss_weight) or self.loss_weight <= 0.0:
            raise ValueError("rollout window loss_weight must be finite and positive")
        if any(
            right != left + 1
            for left, right in zip(self.source_steps, self.source_steps[1:], strict=False)
        ):
            raise ValueError("rollout window source steps must be contiguous")


def collate_training_steps(
    steps: tuple[CIDTrainingStep, ...],
    *,
    pad_token_id: int,
) -> CIDTrainingBatch:
    if not steps:
        raise ValueError("cannot collate an empty CID training batch")
    if any(step.batch.thought_semantic.shape[0] != 1 for step in steps):
        raise ValueError("CIDTrainingStep inputs must each contain exactly one example")

    prompt_ids, prompt_padding_mask = _pad_2d(
        tuple(step.batch.prompt_ids for step in steps),
        pad_value=pad_token_id,
    )
    display_ids, display_padding_mask = _pad_2d(
        tuple(step.batch.display_ids for step in steps),
        pad_value=pad_token_id,
    )
    for row, step in enumerate(steps):
        mask = step.batch.display_padding_mask
        if mask is not None:
            width = step.batch.display_ids.shape[1]
            display_padding_mask[row, :width] |= mask[0].to(
                device=display_padding_mask.device, dtype=torch.bool
            )
    display_noise, _ = _pad_3d(tuple(step.batch.display_noise for step in steps))
    fact_memory, fact_padding_mask = _pad_3d(tuple(step.batch.fact_memory for step in steps))
    percept_memory, percept_padding_mask = _pad_3d(
        tuple(step.batch.percept_memory for step in steps)
    )
    percept_thought_mask = _collate_percept_masks(steps, "thought")
    percept_display_mask = _collate_percept_masks(steps, "display")
    source_memory, source_padding_mask = _pad_3d(tuple(step.batch.source_memory for step in steps))
    display_labels, _ = _pad_2d(
        tuple(step.targets.display_ids for step in steps),
        pad_value=-100,
    )

    batch = CIDTensorBatch(
        thought_semantic=_pad_slot_tensors(tuple(step.batch.thought_semantic for step in steps)),
        thought_ids=(
            _pad_slot_tensors(tuple(step.batch.thought_ids for step in steps))
            if steps[0].batch.thought_ids is not None else None
        ),
        percept_ids=(
            _pad_slot_tensors(tuple(step.batch.percept_ids for step in steps), pad_value=-1)
            if steps[0].batch.percept_ids is not None else None
        ),
        role_features=_pad_slot_tensors(tuple(step.batch.role_features for step in steps)),
        uncertainty=_pad_slot_tensors(
            tuple(step.batch.uncertainty for step in steps), pad_value=1.0
        ),
        local_noise=_pad_slot_tensors(tuple(step.batch.local_noise for step in steps)),
        slot_occupancy=_pad_slot_tensors(tuple(step.batch.slot_occupancy for step in steps)),
        lifecycle_features=_pad_slot_tensors(
            tuple(step.batch.lifecycle_features for step in steps)
        ),
        prompt_ids=prompt_ids,
        display_ids=display_ids,
        display_noise=display_noise,
        fact_memory=fact_memory,
        percept_memory=percept_memory,
        source_memory=source_memory,
        percept_thought_mask=percept_thought_mask,
        percept_display_mask=percept_display_mask,
        prompt_padding_mask=prompt_padding_mask,
        display_padding_mask=display_padding_mask,
        fact_padding_mask=fact_padding_mask,
        percept_padding_mask=percept_padding_mask,
        source_padding_mask=source_padding_mask,
    )
    targets = CIDTargets(
        thought_semantic=_pad_slot_targets(steps, "thought_semantic"),
        thought_mask=_pad_slot_targets(steps, "thought_mask"),
        thought_labels=(
            _pad_slot_targets(steps, "thought_labels", pad_value=-100)
            if steps[0].targets.thought_labels is not None else None
        ),
        convergence_targets=_cat_targets(steps, "convergence_targets"),
        allocation_targets=_pad_slot_targets(steps, "allocation_targets"),
        allocation_mask=_pad_slot_targets(steps, "allocation_mask"),
        display_ids=display_labels,
        display_only_mask=torch.tensor(
            [
                bool(step.targets.display_only_mask.item())
                if step.targets.display_only_mask is not None else False
                for step in steps
            ],
            device=steps[0].batch.thought_semantic.device,
            dtype=torch.bool,
        ),
        display_answer_ids=(
            _pad_2d(
                tuple(step.targets.display_answer_ids for step in steps),
                pad_value=-100,
            )[0]
            if steps[0].targets.display_answer_ids is not None else None
        ),
        display_answer_position_mask=(
            _pad_2d(
                tuple(step.targets.display_answer_position_mask for step in steps),
                pad_value=False,
            )[0]
            if steps[0].targets.display_answer_position_mask is not None else None
        ),
        role_targets=_pad_slot_targets(steps, "role_targets"),
        uncertainty=_pad_slot_targets(steps, "uncertainty", pad_value=1.0),
        noise_delta=_pad_slot_targets(steps, "noise_delta"),
        lifecycle=_pad_slot_targets(steps, "lifecycle", pad_value=-100),
        need_targets=_pad_slot_targets(steps, "need_targets"),
        source_targets=_pad_slot_targets(steps, "source_targets", pad_value=-100),
        need_target_cell_targets=_pad_need_cell_targets(steps, "need_target_cell_targets"),
        need_target_cell_mask=_pad_need_cell_targets(steps, "need_target_cell_mask"),
        need_target_display_targets=_pad_need_display_targets(steps, "need_target_display_targets"),
        need_target_display_mask=_pad_need_display_targets(steps, "need_target_display_mask"),
        argument_presence_targets=_pad_slot_targets(steps, "argument_presence_targets"),
        argument_presence_mask=_pad_slot_targets(steps, "argument_presence_mask"),
        argument_embeddings=_pad_slot_targets(steps, "argument_embeddings"),
        argument_mask=_pad_slot_targets(steps, "argument_mask"),
        revision_targets=_pad_slot_targets(steps, "revision_targets", pad_value=-100),
        refresh_targets=_pad_slot_targets(steps, "refresh_targets", pad_value=-100),
        anchor_presence_targets=_pad_slot_targets(steps, "anchor_presence_targets"),
        anchor_presence_mask=_pad_slot_targets(steps, "anchor_presence_mask"),
        anchor_kind_targets=_pad_slot_targets(steps, "anchor_kind_targets", pad_value=-100),
        anchor_embeddings=_pad_slot_targets(steps, "anchor_embeddings"),
        anchor_mask=_pad_slot_targets(steps, "anchor_mask"),
        link_presence_targets=_pad_slot_targets(steps, "link_presence_targets"),
        link_presence_mask=_pad_slot_targets(steps, "link_presence_mask"),
        link_relation_targets=_pad_slot_targets(steps, "link_relation_targets", pad_value=-100),
        link_target_kind_targets=_pad_slot_targets(
            steps, "link_target_kind_targets", pad_value=-100
        ),
        link_target_embeddings=_pad_slot_targets(steps, "link_target_embeddings"),
        link_mask=_pad_slot_targets(steps, "link_mask"),
    )
    return CIDTrainingBatch(
        example_ids=tuple(step.example_id for step in steps),
        source_steps=tuple(step.source_step for step in steps),
        target_steps=tuple(step.target_step for step in steps),
        batch=batch,
        targets=targets,
    )


@dataclass(frozen=True, slots=True)
class CIDTrainerConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    warmup_steps: int = 0
    lr_decay_steps: int = 0
    lr_schedule: str = "cosine"
    lr_decay_start_steps: int = 0
    min_learning_rate_ratio: float = 0.1
    timestep_min: float = 0.05
    timestep_max: float = 1.0
    rollout_horizon: int = 3
    teacher_forcing_epochs: int = 1
    rollout_ramp_epochs: int = 2
    rollout_allocation_threshold: float = 0.8
    rollout_max_allocations_per_step: int = DEFAULT_MAX_ALLOCATIONS_PER_STEP
    rollout_denoising_steps: int = 8
    rollout_display_revision_fraction: float = DEFAULT_DISPLAY_REVISION_FRACTION
    rollout_display_revision_margin: float = DEFAULT_DISPLAY_REVISION_MARGIN
    rollout_display_repetition_score_multiplier: float = (
        DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER
    )
    semantic_pooling: str = "order-aware-v2"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.warmup_steps < 0 or self.lr_decay_steps < 0 or self.lr_decay_start_steps < 0:
            raise ValueError("learning-rate schedule steps must be non-negative")
        if self.lr_decay_steps and self.warmup_steps > self.lr_decay_steps:
            raise ValueError("warmup_steps cannot exceed lr_decay_steps")
        if self.lr_schedule not in {"cosine", "wsd-linear"}:
            raise ValueError("unsupported learning-rate schedule")
        if (
            self.lr_schedule == "wsd-linear"
            and self.lr_decay_steps
            and not self.warmup_steps <= self.lr_decay_start_steps <= self.lr_decay_steps
        ):
            raise ValueError(
                "WSD decay start must be between warmup and total decay steps"
            )
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be in [0, 1]")
        if not 0.0 <= self.timestep_min <= self.timestep_max <= 1.0:
            raise ValueError("timestep range must satisfy 0 <= min <= max <= 1")
        if self.rollout_horizon <= 0:
            raise ValueError("rollout_horizon must be positive")
        if self.teacher_forcing_epochs < 0 or self.rollout_ramp_epochs < 0:
            raise ValueError("rollout curriculum epoch counts must be non-negative")
        for name in (
            "rollout_allocation_threshold",
            "rollout_display_revision_fraction",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.rollout_max_allocations_per_step <= 0:
            raise ValueError("rollout_max_allocations_per_step must be positive")
        if self.rollout_denoising_steps <= 0:
            raise ValueError("rollout_denoising_steps must be positive")
        if self.rollout_display_revision_margin < 0.0:
            raise ValueError("rollout_display_revision_margin must be non-negative")
        if not 0.0 < self.rollout_display_repetition_score_multiplier <= 1.0:
            raise ValueError("rollout_display_repetition_score_multiplier must be in (0, 1]")
        if self.semantic_pooling not in {"mean-v1", "order-aware-v2"}:
            raise ValueError("unsupported semantic_pooling mode")


@dataclass(frozen=True, slots=True)
class CIDTrainerState:
    transitions_seen: int = 0
    optimizer_steps: int = 0
    epochs_completed: int = 0
    rollout_windows_seen_in_epoch: int = 0


@dataclass(frozen=True, slots=True)
class CIDTrainReport:
    transitions: int
    optimizer_steps: int
    mean_loss: float
    raw_mean_loss: float
    component_mean_losses: dict[str, float] = field(default_factory=dict)
    behavior_counts: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CIDTrainProgress:
    transitions: int
    optimizer_steps: int
    mean_loss: float
    raw_mean_loss: float
    rollout_windows_seen_in_epoch: int
    learning_rate: float
    component_mean_losses: dict[str, float] = field(default_factory=dict)


CID_LOSS_COMPONENT_NAMES = (
    "thought",
    "convergence",
    "allocation",
    "display",
    "roles",
    "uncertainty",
    "noise",
    "lifecycle",
    "intent",
    "source",
    "need_cell_route",
    "need_display_route",
    "argument_presence",
    "argument_ground",
    "revision",
    "refresh",
    "anchor_presence",
    "anchor_kind",
    "anchor_ground",
    "link_presence",
    "link_relation",
    "link_target_kind",
    "link_ground",
    "auxiliary",
)

CID_BEHAVIOR_COUNT_NAMES = (
    "need_tp",
    "need_fp",
    "need_fn",
    "need_tn",
    "source_correct",
    "source_total",
    "convergence_correct",
    "convergence_total",
    "lifecycle_correct",
    "lifecycle_total",
    "display_token_correct",
    "display_token_total",
    "materialized_display_token_correct",
    "materialized_display_token_total",
    "materialized_display_exact",
    "materialized_display_total",
    "rollout_transition_total",
    "rollout_recovery_failures",
)


def _cid_loss_component_values(losses: CIDLoss) -> dict[str, Tensor]:
    return {name: getattr(losses, name).detach().float() for name in CID_LOSS_COMPONENT_NAMES}


def _weighted_cid_loss_mean(
    losses: tuple[CIDLoss, ...],
    weights: tuple[int, ...],
) -> CIDLoss:
    if not losses or len(losses) != len(weights):
        raise ValueError("CID loss groups and weights must be non-empty and aligned")
    if any(weight < 0 for weight in weights):
        raise ValueError("CID loss group weights must be non-negative")
    denominator = float(sum(weights))
    if denominator <= 0.0:
        raise ValueError("CID loss groups require positive total weight")
    fields = ("total", *CID_LOSS_COMPONENT_NAMES)
    values: dict[str, Tensor] = {}
    for name in fields:
        value = getattr(losses[0], name) * weights[0]
        for loss, weight in zip(losses[1:], weights[1:], strict=True):
            value = value + getattr(loss, name) * weight
        values[name] = value / denominator
    return CIDLoss(**values)


def _accumulate_metric_tensors(
    destination: dict[str, Tensor],
    values: Mapping[str, Tensor],
    *,
    scale: float = 1.0,
) -> None:
    for name, value in values.items():
        contribution = value.detach().float() * scale
        destination[name] = (
            destination[name] + contribution if name in destination else contribution
        )


def _metric_tensor_means(
    values: Mapping[str, Tensor],
    denominator: int,
) -> dict[str, float]:
    if not values:
        return {}
    names = tuple(values)
    stacked = torch.stack(tuple(values[name] for name in names)) / max(1, denominator)
    host_values = stacked.detach().cpu().tolist()
    return dict(zip(names, host_values, strict=True))


def _metric_tensor_values(values: Mapping[str, Tensor]) -> dict[str, float]:
    if not values:
        return {}
    names = tuple(values)
    host_values = torch.stack(tuple(values[name] for name in names)).detach().cpu().tolist()
    return dict(zip(names, host_values, strict=True))



def _materialized_complete_display_reference(
    target_text_ids: Tensor,
    *,
    canvas_length: int,
    mask_token_id: int,
    eos_token_id: int,
) -> Tensor:
    """Only score complete answers, not unknown placeholders or transport EOS."""
    if target_text_ids.ndim != 2 or target_text_ids.shape[0] != 1:
        raise ValueError("Display reference must be one token row")
    count = target_text_ids.shape[1]
    if count >= canvas_length:
        raise ValueError("Display reference exceeds physical canvas")
    reference = torch.full(
        (1, canvas_length),
        -100,
        dtype=target_text_ids.dtype,
        device=target_text_ids.device,
    )
    # Partially-known drafts have no complete reference answer yet.
    # Their known visible tokens remain supervised by the neural CE objective.
    if bool((target_text_ids == mask_token_id).any()):
        return reference
    reference[:, :count] = target_text_ids
    reference[:, count] = eos_token_id
    return reference

def _cid_behavior_counts(
    output: CIDTensorOutput,
    targets: CIDTargets,
    *,
    need_threshold: float,
    batch_mask: Tensor | None = None,
    materialized_display_ids: Tensor | None = None,
    materialized_display_targets: Tensor | None = None,
) -> dict[str, Tensor]:
    zero = output.need_logits.new_zeros((), dtype=torch.float32)
    if batch_mask is None:
        batch_mask = torch.ones(
            output.need_logits.shape[0], dtype=torch.bool, device=output.need_logits.device
        )
    if batch_mask.shape != (output.need_logits.shape[0],):
        raise ValueError("behavior batch_mask must have shape [batch]")
    row = batch_mask.bool()

    need_mask = (
        targets.thought_mask.unsqueeze(-1).expand_as(output.need_logits).bool() & row[:, None, None]
    )
    need_prediction = torch.sigmoid(output.need_logits) >= need_threshold
    need_target = targets.need_targets >= 0.5
    counts = {
        "need_tp": (need_prediction & need_target & need_mask).sum().float(),
        "need_fp": (need_prediction & ~need_target & need_mask).sum().float(),
        "need_fn": (~need_prediction & need_target & need_mask).sum().float(),
        "need_tn": (~need_prediction & ~need_target & need_mask).sum().float(),
    }

    source_mask = (targets.source_targets != -100) & row[:, None, None]
    source_correct = zero
    if output.source_logits.shape[-1] > 0:
        source_prediction = output.source_logits.argmax(dim=-1)
        source_correct = ((source_prediction == targets.source_targets) & source_mask).sum().float()
    counts["source_correct"] = source_correct
    counts["source_total"] = source_mask.sum().float()

    convergence_prediction = torch.sigmoid(output.convergence_logits) >= 0.5
    convergence_target = targets.convergence_targets >= 0.5
    counts["convergence_correct"] = (
        ((convergence_prediction == convergence_target) & row).sum().float()
    )
    counts["convergence_total"] = row.sum().float()

    lifecycle_mask = (targets.lifecycle != -100) & row[:, None]
    lifecycle_prediction = output.lifecycle_logits.argmax(dim=-1)
    counts["lifecycle_correct"] = (
        ((lifecycle_prediction == targets.lifecycle) & lifecycle_mask).sum().float()
    )
    counts["lifecycle_total"] = lifecycle_mask.sum().float()

    display_mask = (targets.display_ids != -100) & row[:, None]
    display_prediction = output.display_logits.argmax(dim=-1)
    counts["display_token_correct"] = (
        ((display_prediction == targets.display_ids) & display_mask).sum().float()
    )
    counts["display_token_total"] = display_mask.sum().float()

    materialized_correct = zero
    materialized_total = zero
    materialized_exact = zero
    materialized_rows = zero
    if materialized_display_ids is not None:
        if materialized_display_targets is None:
            raise ValueError("materialized display targets are required with materialized IDs")
        if (
            materialized_display_ids.shape != targets.display_ids.shape
            or materialized_display_targets.shape != targets.display_ids.shape
        ):
            raise ValueError("materialized display tensors must match display target shape")
        materialized_mask = (materialized_display_targets != -100) & row[:, None]
        materialized_correct = (
            (materialized_display_ids == materialized_display_targets) & materialized_mask
        ).sum().float()
        materialized_total = materialized_mask.sum().float()
        rows_with_display = materialized_mask.any(dim=1) & row
        exact_rows = (
            (
                (materialized_display_ids == materialized_display_targets)
                | ~materialized_mask
            ).all(dim=1)
            & rows_with_display
        )
        materialized_exact = exact_rows.sum().float()
        materialized_rows = rows_with_display.sum().float()
    counts["materialized_display_token_correct"] = materialized_correct
    counts["materialized_display_token_total"] = materialized_total
    counts["materialized_display_exact"] = materialized_exact
    counts["materialized_display_total"] = materialized_rows
    return counts


class CIDTrainer:
    CHECKPOINT_VERSION = 4
    SUPPORTED_CHECKPOINT_VERSIONS = (3, 4)

    def __init__(
        self,
        adapter: ILLaDACIDAdapter,
        tensorizer: ILLaDATrajectoryTensorizer,
        config: CIDTrainerConfig | None = None,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        forward_model: torch.nn.Module | None = None,
        gradient_clipper: Callable[[float], Tensor | float] | None = None,
        preserve_reduced_gradients: bool | None = None,
        cpu_gradient_stash_threshold_tokens: int | None = None,
        stage_a_activation_offload_threshold_tokens: int = 512,
        stage_a_activation_offload_budget_bytes: int | None = None,
        stage_a_activation_offload_prefetch_depth: int = 2,
        stage_a_small_tensor_offload_threshold_tokens: int = 0,
        stage_a_small_tensor_offload_min_bytes: int = 64 * 1024,
        stage_a_async_activation_offload: bool = False,
        stage_a_async_gradient_reduction: bool = False,
        flatten_teacher_forcing_horizon: bool = False,
    ) -> None:
        if tensorizer.adapter is not adapter:
            raise ValueError("trainer and trajectory tensorizer must share the same adapter")
        self.adapter = adapter
        self.forward_model = forward_model or adapter
        self.gradient_clipper = gradient_clipper
        if preserve_reduced_gradients is None:
            preserve_reduced_gradients = bool(
                getattr(self.forward_model, "_cid_cpu_offload_reduced_gradients", False)
            )
        self.preserve_reduced_gradients = preserve_reduced_gradients
        if (
            cpu_gradient_stash_threshold_tokens is not None
            and cpu_gradient_stash_threshold_tokens <= 0
        ):
            raise ValueError("CPU gradient-stash threshold must be positive")
        self.cpu_gradient_stash_threshold_tokens = cpu_gradient_stash_threshold_tokens
        if stage_a_activation_offload_threshold_tokens <= 0:
            raise ValueError("Stage A activation-offload threshold must be positive")
        self.stage_a_activation_offload_threshold_tokens = (
            stage_a_activation_offload_threshold_tokens
        )
        if (
            stage_a_activation_offload_budget_bytes is not None
            and stage_a_activation_offload_budget_bytes <= 0
        ):
            raise ValueError("Stage A activation-offload budget must be positive")
        if stage_a_activation_offload_prefetch_depth <= 0:
            raise ValueError("Stage A activation-offload prefetch depth must be positive")
        self.stage_a_activation_offload_budget_bytes = (
            int(stage_a_activation_offload_budget_bytes)
            if stage_a_activation_offload_budget_bytes is not None
            else None
        )
        self.stage_a_activation_offload_prefetch_depth = int(
            stage_a_activation_offload_prefetch_depth
        )
        if stage_a_small_tensor_offload_threshold_tokens < 0:
            raise ValueError("small-tensor offload threshold must be non-negative")
        if stage_a_small_tensor_offload_min_bytes <= 0:
            raise ValueError("small-tensor offload minimum bytes must be positive")
        self.stage_a_small_tensor_offload_threshold_tokens = int(
            stage_a_small_tensor_offload_threshold_tokens
        )
        self.stage_a_small_tensor_offload_min_bytes = int(
            stage_a_small_tensor_offload_min_bytes
        )
        self.stage_a_async_activation_offload = bool(stage_a_async_activation_offload)
        self.stage_a_async_gradient_reduction = bool(stage_a_async_gradient_reduction)
        self.flatten_teacher_forcing_horizon = bool(flatten_teacher_forcing_horizon)
        self.tensorizer = tensorizer
        self.config = config or CIDTrainerConfig()
        if tensorizer.text_encoder.pooling_mode != self.config.semantic_pooling:
            raise ValueError("trainer semantic pooling does not match trajectory tensorizer")
        self._trainable = tuple(
            (name, parameter)
            for name, parameter in adapter.named_parameters()
            if parameter.requires_grad
        )
        if not self._trainable:
            raise ValueError("trainer requires at least one trainable parameter")
        self.optimizer = optimizer or torch.optim.AdamW(
            stage_a_adamw_parameter_groups(
                adapter,
                weight_decay=self.config.weight_decay,
            ),
            lr=self.config.learning_rate,
            weight_decay=0.0,
        )
        # FSDP CPU offload keeps the live parameter shards on host memory between
        # forwards, while tensorization and diffusion corruption still happen on the
        # compute device carried by the frozen text-encoder snapshot.
        device = tensorizer.text_encoder.device
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(self.config.seed)
        self.shuffle_rng = random.Random(self.config.seed)
        self.state = CIDTrainerState()
        # v5 keeps the v4 world-size-independent bucket prefix while randomizing
        # fixed geometry bands and sampling buckets in proportion to their remaining
        # microbatches, avoiding systematic task/length drift across an epoch.
        self.data_order_version = 5
        self._pending_accumulation = 0
        self._pending_examples = 0
        self._pending_global_examples = 0
        self._pending_ddp_unsynced = False
        self._pending_fsdp_unsynced = False
        self._reduced_gradient_accumulator: dict[str, Tensor] = {}
        self._stage_a_cpu_gradient_accumulator: dict[str, Tensor] = {}
        self._stage_a_async_gradient_accumulator: Any | None = None
        self._stage_a_activation_offloader: Any | None = None
        self._stage_a_activation_prefetch_controller: Any | None = None
        self._stage_a_gradient_reducer: Any | None = None
        self._stage_a_manual_sync_required = False
        self._stage_a_backward_cpu_stash_active = False
        self._stage_a_gradient_stash_hook_handles: list[object] = []
        self._gradient_diagnostics_enabled = os.environ.get(
            "CID_GRADIENT_DIAGNOSTICS", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._pending_gradient_example_ids: list[str] = []
        self._npu_cache_release_min_free_bytes = int(
            float(os.environ.get("CID_NPU_CACHE_RELEASE_MIN_FREE_GIB", "0")) * 1024**3
        )
        self._cuda_cache_release_min_free_bytes = int(
            float(os.environ.get("CID_CUDA_CACHE_RELEASE_MIN_FREE_GIB", "0")) * 1024**3
        )
        if (
            getattr(self.forward_model, "_cid_stage_a_ddp", False)
            and self.cpu_gradient_stash_threshold_tokens is not None
        ):
            for name, parameter in self._trainable:
                self._stage_a_gradient_stash_hook_handles.append(
                    parameter.register_post_accumulate_grad_hook(
                        self._make_stage_a_gradient_stash_hook(name)
                    )
                )
        self.pad_token_id = getattr(tensorizer.tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            raise ValueError("training tokenizer must define pad_token_id")
        self.optimizer.zero_grad(set_to_none=True)

    @property
    def trainable_parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self._trainable)

    @property
    def pending_accumulation_steps(self) -> int:
        return self._pending_accumulation

    def train_transition(self, example: TrajectoryExample, source_step: int) -> CIDLoss:
        return self.train_microbatch(((example, source_step),))

    def train_microbatch(
        self,
        transitions: tuple[tuple[TrajectoryExample, int], ...],
        *,
        force_gradient_sync: bool = False,
    ) -> CIDLoss:
        if not transitions:
            raise ValueError("training micro-batch cannot be empty")
        self.forward_model.train()
        samples = tuple(
            self.tensorizer.tensorize(
                example,
                source_step,
                timestep=self._sample_timestep(
                    language_sft=bool(example.metadata.get("cid_language_sft")),
                ),
                generator=self.generator,
            )
            for example, source_step in transitions
        )
        losses, _, _ = self._forward_backward(
            samples,
            force_gradient_sync=force_gradient_sync,
        )
        return losses

    def train_rollout_microbatch(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        *,
        rollout_probability: float,
    ) -> tuple[float, float, int]:
        loss_sum, raw_loss_sum, transitions, _ = self._train_rollout_microbatch_with_metrics(
            windows,
            rollout_probability=rollout_probability,
        )
        return loss_sum, raw_loss_sum, transitions

    def _rollout_step_plan(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        offset: int,
        rollout_states: list[CIDRolloutState | None],
        *,
        rollout_probability: float,
    ) -> tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]]:
        """Plan input source, loss coverage, and closed-loop state advancement separately.

        A terminal or quiescent runtime state must not silently delete later supervised
        transitions. Such rows receive a teacher-forced correction loss while the detached
        closed-loop state remains untouched. If external progress later arrives, rollout resumes
        from the original runtime state rather than from the corrective teacher snapshot.
        """

        use_rollout_flags: list[bool] = []
        execute_rows: list[bool] = []
        advance_state: list[bool] = []
        for index, window in enumerate(windows):
            state = rollout_states[index]
            scheduled_rollout = (
                offset > 0 and state is not None and self.shuffle_rng.random() < rollout_probability
            )
            runtime_ready = True
            if scheduled_rollout and state is not None:
                if state.terminal:
                    runtime_ready = False
                elif state.quiescent:
                    runtime_ready = self.tensorizer.rollout_external_progress(
                        window.example,
                        window.source_steps[offset] + 1,
                        state,
                    )
            use_rollout = scheduled_rollout and runtime_ready
            real_row = not window.is_padding
            use_rollout_flags.append(use_rollout)
            execute_rows.append(real_row)
            # Teacher forcing selected by scheduled sampling intentionally resets the
            # rollout state. Coverage-only correction for a blocked runtime row does not.
            advance_state.append(real_row and (not scheduled_rollout or runtime_ready))
        return tuple(use_rollout_flags), tuple(execute_rows), tuple(advance_state)

    def _maybe_release_npu_cache(self) -> None:
        """Return reclaimable allocator cache before HCCL when NPU free HBM is low."""
        threshold = self._npu_cache_release_min_free_bytes
        device = self.tensorizer.text_encoder.device
        if threshold <= 0 or device.type != "npu":
            return
        npu = getattr(torch, "npu", None)
        if npu is None or not hasattr(npu, "mem_get_info") or not hasattr(npu, "empty_cache"):
            return
        free_before, total = npu.mem_get_info(device)
        if int(free_before) >= threshold:
            return
        reserved = int(npu.memory_reserved(device))
        allocated = int(npu.memory_allocated(device))
        reclaimable = max(0, reserved - allocated)
        if reclaimable < 256 * 1024**2:
            return
        npu.empty_cache()
        if self._gradient_diagnostics_enabled:
            free_after, _ = npu.mem_get_info(device)
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 0
            )
            print(
                "CID_NPU_CACHE_RELEASE "
                + json.dumps(
                    {
                        "rank": rank,
                        "free_before_gib": int(free_before) / 1024**3,
                        "free_after_gib": int(free_after) / 1024**3,
                        "allocated_gib": allocated / 1024**3,
                        "reserved_gib": reserved / 1024**3,
                        "reclaimable_gib": reclaimable / 1024**3,
                        "total_gib": int(total) / 1024**3,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def _maybe_release_cuda_cache(self) -> None:
        """Reclaim *unused* CUDA allocator blocks only when free VRAM is critically low."""
        if self._cuda_cache_release_min_free_bytes <= 0:
            return
        device = self.tensorizer.text_encoder.device
        if device.type != "cuda":
            return
        free, _ = torch.cuda.mem_get_info(device)
        if free >= self._cuda_cache_release_min_free_bytes:
            return
        reserved = torch.cuda.memory_reserved(device)
        allocated = torch.cuda.memory_allocated(device)
        if reserved - allocated >= 256 * 1024**2:
            torch.cuda.empty_cache()

    def _distributed_global_batch_size(self, local_rows: int) -> int:
        if local_rows < 0:
            raise ValueError("local valid-row count must be non-negative")
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return local_rows
        total = torch.tensor(
            [local_rows],
            dtype=torch.int64,
            device=self.tensorizer.text_encoder.device,
        )
        torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        return int(total.item())

    def _target_global_examples_per_step(self) -> int:
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        return self.config.micro_batch_size * self.config.gradient_accumulation_steps * world_size

    def _distributed_global_batch_sizes(
        self, local_rows: tuple[int, ...]
    ) -> tuple[int, ...]:
        if any(rows < 0 for rows in local_rows):
            raise ValueError("local valid-row counts must be non-negative")
        if not local_rows:
            return ()
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return local_rows
        totals = torch.tensor(
            local_rows,
            dtype=torch.int64,
            device=self.tensorizer.text_encoder.device,
        )
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
        return tuple(int(value) for value in totals.detach().cpu().tolist())

    def _teacher_forcing_flattening_safe(self) -> bool:
        if not self.flatten_teacher_forcing_horizon:
            return False
        if any(parameter.requires_grad for parameter in self.adapter.backbone.parameters()):
            return False
        if bool(getattr(self.adapter, "_router_aux_loss_enabled", False)):
            return False
        dropout_types = (
            torch.nn.Dropout,
            torch.nn.Dropout1d,
            torch.nn.Dropout2d,
            torch.nn.Dropout3d,
            torch.nn.AlphaDropout,
            torch.nn.FeatureAlphaDropout,
        )
        for module in self.forward_model.modules():
            if isinstance(module, dropout_types) and float(module.p) > 0.0:
                return False
        config = getattr(self.adapter.backbone, "config", None)
        if config is not None:
            for name in (
                "attention_dropout",
                "resid_pdrop",
                "embd_pdrop",
                "hidden_dropout",
                "hidden_dropout_prob",
            ):
                value = getattr(config, name, 0.0)
                if isinstance(value, (int, float)) and float(value) > 0.0:
                    return False
        return True

    def _train_teacher_forced_flattened_microbatch(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        *,
        physical_batch_size: int,
        loss_weight: float,
        force_gradient_sync: bool,
    ) -> tuple[float, float, int, dict[str, Tensor]]:
        rollout_length = len(windows[0].source_steps)
        raw_units: list[tuple[int, int, int, tuple[bool, ...]]] = []
        for offset in range(rollout_length):
            for start in range(0, len(windows), physical_batch_size):
                stop = min(start + physical_batch_size, len(windows))
                sample_mask = tuple(not window.is_padding for window in windows[start:stop])
                raw_units.append((offset, start, stop, sample_mask))

        local_counts = tuple(sum(unit[3]) for unit in raw_units)
        global_counts = self._distributed_global_batch_sizes(local_counts)
        units = tuple(
            (*unit, global_count)
            for unit, global_count in zip(raw_units, global_counts, strict=True)
        )

        max_fused_rows = physical_batch_size * rollout_length
        target_global = self._target_global_examples_per_step()
        simulated_pending = self._pending_global_examples
        execution_groups: list[list[tuple[int, int, int, tuple[bool, ...], int]]] = []
        current: list[tuple[int, int, int, tuple[bool, ...], int]] = []
        current_rows = 0

        def flush_group() -> None:
            nonlocal current, current_rows
            if current:
                execution_groups.append(current)
                current = []
                current_rows = 0

        for unit in units:
            offset, start, stop, sample_mask, global_count = unit
            del offset, sample_mask
            unit_rows = stop - start
            if global_count == 0:
                flush_group()
                execution_groups.append([unit])
                continue
            if current and current_rows + unit_rows > max_fused_rows:
                flush_group()
            current.append(unit)
            current_rows += unit_rows
            simulated_pending += global_count
            if simulated_pending >= target_global:
                flush_group()
                simulated_pending = 0
        flush_group()

        loss_sum_tensor: Tensor | None = None
        raw_loss_sum_tensor: Tensor | None = None
        transition_count = 0
        component_sums: dict[str, Tensor] = {}
        for group in execution_groups:
            samples: list[CIDTrainingStep] = []
            combined_mask: list[bool] = []
            segments: list[tuple[int, int, tuple[bool, ...]]] = []
            global_batch_size = 0
            for offset, start, stop, sample_mask, global_count in group:
                segment_start = len(samples)
                for window in windows[start:stop]:
                    samples.append(
                        self.tensorizer.tensorize(
                            window.example,
                            window.source_steps[offset],
                            timestep=self._sample_timestep(language_sft=window.is_language_sft),
                            generator=self.generator,
                            rollout_state=None,
                            rollout_denoising_steps=self.config.rollout_denoising_steps,
                            **({"native_revision_course_sample": not window.is_padding,
                                "native_revision_course_padding": window.is_padding}
                               if window.native_revision_course else {}),
                            **({"native_need_route_sample": not window.is_padding,
                                "native_need_route_padding": window.is_padding}
                               if window.native_need_route else {}),
                        )
                    )
                segment_stop = len(samples)
                combined_mask.extend(sample_mask)
                segments.append((segment_start, segment_stop, sample_mask))
                global_batch_size += global_count

            effective_batch_size = sum(combined_mask)
            if global_batch_size == 0:
                del samples
                continue
            loss_groups: list[tuple[bool, ...]] = []
            if len(segments) > 1:
                total_rows = len(samples)
                for start, stop, sample_mask in segments:
                    mask = [False] * total_rows
                    mask[start:stop] = sample_mask
                    loss_groups.append(tuple(mask))
            losses, output, training_batch = self._forward_backward(
                tuple(samples),
                loss_scale=loss_weight,
                sample_mask=tuple(combined_mask),
                allow_optimizer_step=True,
                global_effective_batch_size=global_batch_size,
                force_gradient_sync=force_gradient_sync,
                loss_groups=tuple(loss_groups) if loss_groups else None,
            )
            raw_loss = losses.total.detach().float() * effective_batch_size
            weighted_loss = raw_loss * loss_weight
            raw_loss_sum_tensor = (
                raw_loss
                if raw_loss_sum_tensor is None
                else raw_loss_sum_tensor + raw_loss
            )
            loss_sum_tensor = (
                weighted_loss
                if loss_sum_tensor is None
                else loss_sum_tensor + weighted_loss
            )
            transition_count += effective_batch_size
            _accumulate_metric_tensors(
                component_sums,
                _cid_loss_component_values(losses),
                scale=effective_batch_size,
            )
            del output, training_batch, losses, samples

        if loss_sum_tensor is None or raw_loss_sum_tensor is None:
            return 0.0, 0.0, transition_count, component_sums
        loss_sum, raw_loss_sum = (
            float(value)
            for value in torch.stack((loss_sum_tensor, raw_loss_sum_tensor))
            .detach()
            .cpu()
            .tolist()
        )
        return loss_sum, raw_loss_sum, transition_count, component_sums

    def _train_rollout_microbatch_with_metrics(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        *,
        rollout_probability: float,
        physical_micro_batch_size: int | None = None,
        force_gradient_sync: bool = False,
    ) -> tuple[float, float, int, dict[str, Tensor]]:
        if not windows:
            raise ValueError("rollout micro-batch cannot be empty")
        if not 0.0 <= rollout_probability <= 1.0:
            raise ValueError("rollout_probability must be in [0, 1]")
        if physical_micro_batch_size is not None and physical_micro_batch_size <= 0:
            raise ValueError("physical micro-batch size must be positive")
        lengths = {len(window.source_steps) for window in windows}
        if len(lengths) != 1:
            raise ValueError("rollout micro-batch windows must have the same length")
        loss_weights = {window.loss_weight for window in windows}
        if len(loss_weights) != 1:
            raise ValueError("rollout micro-batch windows must have the same loss_weight")
        loss_weight = next(iter(loss_weights))
        if len({(window.is_language_sft, window.native_revision_course, window.native_need_route)
                for window in windows}) != 1:
            raise ValueError("CID, language_sft, and native revision require separate microbatches")

        rollout_states: list[CIDRolloutState | None] = [None] * len(windows)
        failed_rollout_rows = [False] * len(windows)
        loss_sum_tensor: Tensor | None = None
        raw_loss_sum_tensor: Tensor | None = None
        transition_count = 0
        component_sums: dict[str, Tensor] = {}
        rollout_length = next(iter(lengths))
        physical_batch_size = physical_micro_batch_size or len(windows)
        if (
            rollout_probability == 0.0
            and rollout_length > 1
            and self._teacher_forcing_flattening_safe()
        ):
            return self._train_teacher_forced_flattened_microbatch(
                windows,
                physical_batch_size=physical_batch_size,
                loss_weight=loss_weight,
                force_gradient_sync=force_gradient_sync,
            )
        for offset in range(rollout_length):
            use_rollout_flags, sample_mask, advance_state = self._rollout_step_plan(
                windows,
                offset,
                rollout_states,
                rollout_probability=rollout_probability,
            )
            sample_mask = list(sample_mask)
            advance_state = list(advance_state)
            next_states = list(rollout_states)
            for start in range(0, len(windows), physical_batch_size):
                stop = min(start + physical_batch_size, len(windows))
                chunk_windows = windows[start:stop]
                samples: list[CIDTrainingStep] = []
                for index, window in enumerate(chunk_windows, start=start):
                    timestep = self._sample_timestep(language_sft=window.is_language_sft)
                    use_rollout = use_rollout_flags[index] and not failed_rollout_rows[index]
                    if failed_rollout_rows[index]:
                        sample_mask[index] = False
                        advance_state[index] = False
                    generator_state_before_rollout = (
                        self.generator.get_state().cpu() if use_rollout else None
                    )
                    try:
                        sample = self.tensorizer.tensorize(
                            window.example,
                            window.source_steps[offset],
                            timestep=timestep,
                            generator=self.generator,
                            rollout_state=(rollout_states[index] if use_rollout else None),
                            rollout_denoising_steps=self.config.rollout_denoising_steps,
                            **({"native_revision_course_sample": sample_mask[index],
                                "native_revision_course_padding": not sample_mask[index]}
                               if window.native_revision_course else {}),
                            **({"native_need_route_sample": sample_mask[index],
                                "native_need_route_padding": not sample_mask[index]}
                               if window.native_need_route else {}),
                        )
                    except CIDRolloutRecoveryError:
                        if not use_rollout or not sample_mask[index]:
                            raise
                        # Closed-loop state drift can make the teacher transition
                        # unrecoverable under runtime allocation limits. Mask this row
                        # from the failed transition onward while keeping a teacher-forced
                        # placeholder so distributed collation remains shape-consistent.
                        assert generator_state_before_rollout is not None
                        self.generator.set_state(generator_state_before_rollout)
                        failed_rollout_rows[index] = True
                        sample_mask[index] = False
                        advance_state[index] = False
                        sample = self.tensorizer.tensorize(
                            window.example,
                            window.source_steps[offset],
                            timestep=timestep,
                            generator=self.generator,
                            rollout_state=None,
                            rollout_denoising_steps=self.config.rollout_denoising_steps,
                        )
                    samples.append(sample)
                chunk_mask = sample_mask[start:stop]
                effective_batch_size = sum(chunk_mask)
                # All data-parallel ranks use the same globally valid-example count for
                # accumulation, including ranks whose local shard contains only padding.
                global_batch_size = self._distributed_global_batch_size(effective_batch_size)
                if global_batch_size == 0:
                    del samples
                    continue
                losses, output, training_batch = self._forward_backward(
                    tuple(samples),
                    loss_scale=loss_weight,
                    sample_mask=chunk_mask,
                    allow_optimizer_step=True,
                    global_effective_batch_size=global_batch_size,
                    force_gradient_sync=force_gradient_sync,
                )
                raw_loss = losses.total.detach().float() * effective_batch_size
                weighted_loss = raw_loss * loss_weight
                raw_loss_sum_tensor = (
                    raw_loss
                    if raw_loss_sum_tensor is None
                    else raw_loss_sum_tensor + raw_loss
                )
                loss_sum_tensor = (
                    weighted_loss
                    if loss_sum_tensor is None
                    else loss_sum_tensor + weighted_loss
                )
                transition_count += effective_batch_size
                _accumulate_metric_tensors(
                    component_sums,
                    _cid_loss_component_values(losses),
                    scale=effective_batch_size,
                )
                # Preserve terminal/quiescent rows exactly as the runtime would: they do
                # not acquire a new model state until a later scheduled-sampling decision
                # teacher-forces them or external progress resumes a quiescent rollout.
                if offset + 1 < rollout_length and rollout_probability > 0.0:
                    for chunk_index, sample in enumerate(samples):
                        index = start + chunk_index
                        if not advance_state[index]:
                            continue
                        next_states[index] = self._rollout_state_from_prediction(
                            sample,
                            training_batch,
                            output,
                            example=windows[index].example,
                            batch_index=chunk_index,
                        )
                del output, training_batch, losses, samples
            if offset + 1 < rollout_length and rollout_probability > 0.0:
                rollout_states = next_states
        if loss_sum_tensor is None or raw_loss_sum_tensor is None:
            loss_sum = 0.0
            raw_loss_sum = 0.0
        else:
            loss_sum, raw_loss_sum = (
                float(value)
                for value in torch.stack(
                    (loss_sum_tensor, raw_loss_sum_tensor)
                ).detach().cpu().tolist()
            )
        return loss_sum, raw_loss_sum, transition_count, component_sums

    def _forward_backward(
        self,
        samples: tuple[CIDTrainingStep, ...],
        *,
        loss_scale: float = 1.0,
        sample_mask: tuple[bool, ...] | None = None,
        allow_optimizer_step: bool = True,
        global_effective_batch_size: int | None = None,
        force_gradient_sync: bool = False,
        loss_groups: tuple[tuple[bool, ...], ...] | None = None,
    ) -> tuple[CIDLoss, CIDTensorOutput, CIDTrainingBatch]:
        if not samples:
            raise ValueError("training samples cannot be empty")
        if not math.isfinite(loss_scale) or loss_scale <= 0.0:
            raise ValueError("loss_scale must be finite and positive")
        if sample_mask is not None and len(sample_mask) != len(samples):
            raise ValueError("sample_mask length must match training samples")
        resolved_sample_mask = sample_mask if sample_mask is not None else (True,) * len(samples)
        if loss_groups is not None:
            coverage = [0] * len(samples)
            for group in loss_groups:
                if len(group) != len(samples):
                    raise ValueError("loss group length must match training samples")
                for index, selected in enumerate(group):
                    if selected:
                        coverage[index] += 1
            if tuple(coverage) != tuple(int(selected) for selected in resolved_sample_mask):
                raise ValueError("loss groups must partition the valid sample mask exactly")
        # This boundary is reached by both rollout training and flattened
        # teacher forcing.  In the latter case a global batch size is already
        # known, so cache reclamation must not depend on the size all-reduce.
        # Reclaim before collation to leave room for both the batch and the
        # backbone's temporary NPU convolution workspaces.
        self._maybe_release_npu_cache()
        self._maybe_release_cuda_cache()
        training_batch = collate_training_steps(
            samples,
            pad_token_id=int(self.pad_token_id),
        )
        effective_batch_size = sum(resolved_sample_mask)
        valid_rows = torch.tensor(
            resolved_sample_mask,
            dtype=torch.bool,
            device=training_batch.batch.thought_semantic.device,
        )
        training_batch.batch.sample_mask = valid_rows
        if global_effective_batch_size is None:
            global_effective_batch_size = self._distributed_global_batch_size(effective_batch_size)
        if global_effective_batch_size < effective_batch_size:
            raise ValueError("global valid-example count cannot be below the local count")
        will_step = (
            allow_optimizer_step
            and self._pending_global_examples + global_effective_batch_size
            >= self._target_global_examples_per_step()
        )
        sequence_tokens = (
            int(training_batch.batch.thought_semantic.shape[1])
            + int(training_batch.batch.prompt_ids.shape[1])
            + int(training_batch.batch.display_ids.shape[1])
        )
        stage_a_ddp = bool(getattr(self.forward_model, "_cid_stage_a_ddp", False))
        use_stage_a_cpu_stash = bool(
            stage_a_ddp
            and self.cpu_gradient_stash_threshold_tokens is not None
            and training_batch.batch.thought_semantic.device.type == "cuda"
            and sequence_tokens >= self.cpu_gradient_stash_threshold_tokens
        )
        if use_stage_a_cpu_stash:
            # Long sequences need the GPU headroom currently occupied by gradients from
            # earlier no_sync micro-batches. Keep those exact FP32 gradients on host
            # memory until this memory-heavy region has passed.
            self._stash_stage_a_gradients_to_cpu()
            self._stage_a_manual_sync_required = True
        elif self._stage_a_stash_has_data():
            # Return to the fast GPU accumulation path as soon as a short sequence arrives.
            # Keep manual synchronization enabled for this optimizer interval so DDP never
            # has to infer bucket state across the host round-trip.
            self._restore_stage_a_gradients_from_cpu()
            self._stage_a_manual_sync_required = True

        # Stage A uses one deterministic manual gradient reduction at optimizer-step
        # boundaries.  Whether a rank enters the CPU gradient-stash path depends on
        # its local sequence geometry, so allowing non-stashing ranks to fall back to
        # DDP's automatic reducer would mix two different collective streams across
        # ranks.  Keeping every Stage A backward under no_sync makes the collective
        # sequence rank-independent while preserving the same globally averaged
        # gradient at the optimizer step.
        use_stage_a_no_sync = bool(stage_a_ddp)
        use_stage_b_no_sync = bool(
            getattr(self.forward_model, "_cid_fsdp_no_sync_accumulation", False)
            and not will_step
            and not force_gradient_sync
        )
        use_no_sync = use_stage_a_no_sync or use_stage_b_no_sync
        sync_context = self.forward_model.no_sync() if use_no_sync else nullcontext()
        if (
            self.preserve_reduced_gradients
            and self._pending_accumulation
            and not self._pending_fsdp_unsynced
        ):
            self._stash_reduced_gradients()
        # Long Stage-A examples can leave less than one embedding-gradient's worth
        # of free VRAM during backward. Prefer cid-engine's pinned asynchronous
        # saved-tensor path and retain the blocking implementation as a compatibility
        # fallback for older engine builds.
        saved_tensor_context = nullcontext()
        accelerator_type = training_batch.batch.thought_semantic.device.type
        if (
            stage_a_ddp
            and accelerator_type in {"cuda", "npu"}
            and sequence_tokens >= self.stage_a_activation_offload_threshold_tokens
        ):
            parameter_storages = {
                parameter.untyped_storage().data_ptr()
                for parameter in self.forward_model.parameters()
                if parameter.device.type == accelerator_type
            }
            min_saved_tensor_bytes = (
                self.stage_a_small_tensor_offload_min_bytes
                if self.stage_a_small_tensor_offload_threshold_tokens > 0
                and sequence_tokens >= self.stage_a_small_tensor_offload_threshold_tokens
                else 1024**2
            )
            offload_budget_bytes = (
                self.stage_a_activation_offload_budget_bytes
                if self.stage_a_activation_offload_budget_bytes is not None
                else (12 if sequence_tokens >= 1024 else 8) * 1024**3
            )
            if (
                accelerator_type == "cuda"
                and self.stage_a_async_activation_offload
                and self._stage_a_activation_offloader is None
            ):
                engine = cuda_engine(
                    training_batch.batch.thought_semantic,
                    capability="AsyncPinnedActivationOffloader",
                )
                if engine is not None:
                    self._stage_a_activation_offloader = engine.AsyncPinnedActivationOffloader(
                        training_batch.batch.thought_semantic.device,
                        max_bytes=offload_budget_bytes,
                        min_tensor_bytes=min_saved_tensor_bytes,
                        prefetch_depth=self.stage_a_activation_offload_prefetch_depth,
                        requires_grad_only=True,
                    )
            if (
                self.stage_a_async_activation_offload
                and self._stage_a_activation_offloader is not None
            ):
                self._stage_a_activation_offloader.max_bytes = offload_budget_bytes
                self._stage_a_activation_offloader.min_tensor_bytes = min_saved_tensor_bytes
                if self._stage_a_activation_prefetch_controller is None:
                    engine = native_engine(capability="LayerActivationPrefetchController")
                    decoder = self.adapter.hidden_backbone()
                    layers = getattr(decoder, "layers", None)
                    if engine is not None and layers is not None and len(layers) > 0:
                        self._stage_a_activation_prefetch_controller = (
                            engine.LayerActivationPrefetchController(
                                layers,
                                self._stage_a_activation_offloader,
                                prefetch_layers=self.stage_a_activation_offload_prefetch_depth,
                            )
                        )
                saved_tensor_context = self._stage_a_activation_offloader.saved_tensors_context(
                    excluded_storage_ptrs=parameter_storages
                )
            else:
                offloaded_bytes = 0

                def pack_saved_tensor(tensor: torch.Tensor) -> object:
                    nonlocal offloaded_bytes
                    if tensor.device.type != accelerator_type or not tensor.requires_grad:
                        return tensor
                    if tensor.untyped_storage().data_ptr() in parameter_storages:
                        return tensor
                    tensor_bytes = tensor.numel() * tensor.element_size()
                    if tensor_bytes < min_saved_tensor_bytes:
                        return tensor
                    if offloaded_bytes + tensor_bytes > offload_budget_bytes:
                        return tensor
                    offloaded_bytes += tensor_bytes
                    return (tensor.device, tensor.to(device="cpu", copy=True))

                def unpack_saved_tensor(packed: object) -> torch.Tensor:
                    if isinstance(packed, tuple):
                        device, tensor = packed
                        return tensor.to(device=device)
                    return packed

                saved_tensor_context = torch.autograd.graph.saved_tensors_hooks(
                    pack_saved_tensor,
                    unpack_saved_tensor,
                )
        async_stage_a_reduce_requested = bool(
            self.stage_a_async_gradient_reduction and stage_a_ddp and will_step
        )
        if async_stage_a_reduce_requested and self._stage_a_gradient_reducer is None:
            engine = native_engine(capability="AsyncBucketedGradientReducer")
            if engine is not None:
                self._stage_a_gradient_reducer = engine.AsyncBucketedGradientReducer(
                    self._trainable,
                    bucket_cap_mb=25.0,
                )
        # Sequence geometry is rank-local, so one rank can enter the CPU gradient
        # stash path while another rank remains eligible for asynchronous reduction.
        # Mixing those paths at the same optimizer boundary corrupts the collective
        # sequence: the async rank launches reducer buckets from backward hooks while
        # the stashing rank later enters the deterministic manual reducer.  Require a
        # unanimous decision before any rank starts the async reducer.
        use_async_stage_a_reduce = bool(
            async_stage_a_reduce_requested
            and self._stage_a_gradient_reducer is not None
            and not use_stage_a_cpu_stash
        )
        if async_stage_a_reduce_requested:
            use_async_stage_a_reduce = _distributed_all_true(
                use_async_stage_a_reduce,
                device=training_batch.batch.thought_semantic.device,
            )
        reducer = self._stage_a_gradient_reducer if use_async_stage_a_reduce else None
        reducer_started = False
        reducer_finished = False
        self._stage_a_backward_cpu_stash_active = use_stage_a_cpu_stash
        try:
            with sync_context, saved_tensor_context:
                output = self.forward_model(training_batch.batch)
                if loss_groups is None:
                    losses = cid_loss(output, training_batch.targets, batch_mask=valid_rows)
                else:
                    grouped_losses: list[CIDLoss] = []
                    group_weights: list[int] = []
                    for group in loss_groups:
                        group_mask = torch.tensor(
                            group,
                            dtype=torch.bool,
                            device=valid_rows.device,
                        )
                        grouped_losses.append(
                            cid_loss(output, training_batch.targets, batch_mask=group_mask)
                        )
                        group_weights.append(sum(group))
                    losses = (
                        _weighted_cid_loss_mean(tuple(grouped_losses), tuple(group_weights))
                        if effective_batch_size > 0
                        else cid_loss(output, training_batch.targets, batch_mask=valid_rows)
                    )
                if not bool(torch.isfinite(losses.total)):
                    names = ", ".join(training_batch.example_ids)
                    raise FloatingPointError(
                        f"non-finite CID loss for training micro-batch: {names}"
                    )
                if self._gradient_diagnostics_enabled:
                    self._pending_gradient_example_ids.extend(
                        example_id
                        for example_id, selected in zip(
                            training_batch.example_ids,
                            resolved_sample_mask,
                            strict=True,
                        )
                        if selected
                    )
                    if len(self._pending_gradient_example_ids) > 256:
                        del self._pending_gradient_example_ids[:-256]
                if reducer is not None:
                    reducer.start()
                    reducer_started = True
                (losses.total * effective_batch_size * loss_scale).backward()
                if reducer_started:
                    reducer.finish()
                    reducer_finished = True
                    self._stage_a_manual_sync_required = False
        except BaseException as exc:
            if reducer_started and not reducer_finished:
                reducer.abort()
            if (
                stage_a_ddp
                and accelerator_type == "cuda"
                and isinstance(exc, torch.OutOfMemoryError)
                and os.environ.get("CID_STAGE_A_FAIL_FAST_ON_CUDA_OOM") == "1"
            ):
                # torchrun terminates its peers on nonzero rank exit, instead of
                # leaving them inside an unmatched collective until the watchdog.
                rank = torch.distributed.get_rank()
                print(f"CID_STAGE_A_FATAL_OOM rank={rank}: {exc}", flush=True)
                os._exit(75)
            raise
        finally:
            self._stage_a_backward_cpu_stash_active = False
        if use_stage_a_cpu_stash:
            # The post-accumulate hooks normally leave no live GPU gradients.
            # Keep this pass as a correctness fallback for any parameter whose
            # autograd path did not invoke a leaf hook.
            self._stash_stage_a_gradients_to_cpu()
        if stage_a_ddp:
            self._pending_ddp_unsynced = bool(
                not reducer_finished
                and (use_stage_a_no_sync or self._stage_a_manual_sync_required)
            )
        if getattr(self.forward_model, "_cid_fsdp_no_sync_accumulation", False):
            self._pending_fsdp_unsynced = use_stage_b_no_sync
        self._pending_accumulation += 1
        self._pending_examples += effective_batch_size
        self._pending_global_examples += global_effective_batch_size
        self.state = CIDTrainerState(
            transitions_seen=self.state.transitions_seen + effective_batch_size,
            optimizer_steps=self.state.optimizer_steps,
            epochs_completed=self.state.epochs_completed,
            rollout_windows_seen_in_epoch=self.state.rollout_windows_seen_in_epoch,
        )
        if (
            allow_optimizer_step
            and self._pending_global_examples >= self._target_global_examples_per_step()
        ):
            self._optimizer_step()
        return losses, output, training_batch

    def _rollout_state_from_prediction(
        self,
        sample: CIDTrainingStep,
        training_batch: CIDTrainingBatch,
        output: CIDTensorOutput,
        *,
        example: TrajectoryExample,
        batch_index: int,
    ) -> CIDRolloutState:
        input_batch = training_batch.batch
        # ``collate_training_steps`` pads every example to the widest thought
        # capacity in the micro-batch.  A rollout state belongs to one example,
        # so carrying the padded width into its next transition can make a
        # smaller-capacity trajectory fail tensorizer geometry validation.
        thought_slots = sample.batch.thought_semantic.shape[1]
        slot_slice = slice(0, thought_slots)
        occupancy = (
            input_batch.slot_occupancy[batch_index : batch_index + 1, slot_slice].detach().bool()
        )
        previous_occupancy = occupancy
        input_lifecycle = input_batch.lifecycle_features[
            batch_index : batch_index + 1, slot_slice
        ]
        retired_index = MODELED_LIFECYCLES.index(CellLifecycle.RETIRED)
        engine = cuda_engine(
            output.allocation_logits,
            capability="rollout_slot_transition",
        )
        if engine is not None:
            (
                next_occupancy,
                lifecycle_indices,
                revision_indices,
                input_lifecycle_indices,
                input_lifecycle_present,
                provisional_live_slots,
            ) = engine.rollout_slot_transition(
                occupancy.squeeze(-1),
                output.allocation_logits[
                    batch_index : batch_index + 1, slot_slice
                ].detach(),
                output.lifecycle_logits[
                    batch_index : batch_index + 1, slot_slice
                ].detach(),
                output.revision_logits[
                    batch_index : batch_index + 1, slot_slice
                ].detach(),
                input_lifecycle.detach(),
                threshold=self.config.rollout_allocation_threshold,
                max_allocations=self.config.rollout_max_allocations_per_step,
                retired_index=retired_index,
            )
            occupancy = next_occupancy.unsqueeze(-1)
            live_slots = provisional_live_slots[0]
        else:
            allocation = prefix_allocation_mask(
                occupancy,
                output.allocation_logits[
                    batch_index : batch_index + 1, slot_slice
                ].detach(),
                threshold=self.config.rollout_allocation_threshold,
                max_allocations=self.config.rollout_max_allocations_per_step,
            ).unsqueeze(-1)
            occupancy = occupancy | (~occupancy & allocation)
            lifecycle_indices = output.lifecycle_logits[
                batch_index : batch_index + 1, slot_slice
            ].argmax(dim=-1)
            revision_indices = output.revision_logits[
                batch_index : batch_index + 1, slot_slice
            ].argmax(dim=-1)
            input_lifecycle_indices = input_lifecycle.argmax(dim=-1)
            input_lifecycle_present = input_lifecycle.abs().sum(dim=-1).ne(0)
            previous_retired = previous_occupancy.squeeze(-1) & (
                input_lifecycle_indices == retired_index
            )
            newly_allocated = occupancy.squeeze(-1) & ~previous_occupancy.squeeze(-1)
            predicted_retired = lifecycle_indices == retired_index
            live_slots = (
                occupancy.squeeze(-1)
                & ~previous_retired
                & (~predicted_retired | newly_allocated)
            )[0]

        display_length = sample.batch.display_ids.shape[1]
        previous_display_ids = input_batch.display_ids[
            batch_index : batch_index + 1, :display_length
        ]
        revision_controller = None
        if self.tensorizer.adapter.config.backbone_protocol == "lfm-native":
            revision_controller = sample.display_revision_controller or DisplayRevisionController()
            revision_controller.observe_native_step(sample.target_step)
            display_ids = revision_controller.refine_native_display(
                self.tensorizer.native_decoder,
                previous_display_ids,
                output.display_logits[batch_index : batch_index + 1, :display_length],
                revision_fraction=self.config.rollout_display_revision_fraction,
                revision_margin=self.config.rollout_display_revision_margin,
                repetition_score_multiplier=self.config.rollout_display_repetition_score_multiplier,
            )
        else:
            display_ids = self.tensorizer.scheduler.refine_display(
                previous_display_ids,
                output.display_logits[batch_index : batch_index + 1, :display_length],
                reveal_fraction=denoising_reveal_fraction(
                    sample.diffusion_step, self.config.rollout_denoising_steps
                ),
                revision_fraction=self.config.rollout_display_revision_fraction,
                revision_margin=self.config.rollout_display_revision_margin,
                repetition_score_multiplier=self.config.rollout_display_repetition_score_multiplier,
            )

        materializer_config = CIDMaterializerConfig()
        equilibrium_flag = (
            torch.sigmoid(output.convergence_logits[batch_index : batch_index + 1].float())
            >= materializer_config.convergence_threshold
        )
        control_snapshot = torch.cat(
            (
                occupancy.squeeze(-1).long().reshape(-1),
                previous_occupancy.squeeze(-1).long().reshape(-1),
                lifecycle_indices.long().reshape(-1),
                revision_indices.long().reshape(-1),
                input_lifecycle_indices.long().reshape(-1),
                input_lifecycle_present.long().reshape(-1),
                equilibrium_flag.long().reshape(-1),
                display_ids.long().reshape(-1),
                previous_display_ids.long().reshape(-1),
            )
        ).detach().cpu().tolist()

        cursor = 0
        occupancy_host = tuple(
            bool(value)
            for value in control_snapshot[cursor : cursor + thought_slots]
        )
        cursor += thought_slots
        previous_occupancy_host = tuple(
            bool(value) for value in control_snapshot[cursor : cursor + thought_slots]
        )
        cursor += thought_slots
        lifecycle_host = tuple(
            int(value) for value in control_snapshot[cursor : cursor + thought_slots]
        )
        cursor += thought_slots
        revision_host = tuple(
            int(value) for value in control_snapshot[cursor : cursor + thought_slots]
        )
        cursor += thought_slots
        input_lifecycle_host = tuple(
            int(value) for value in control_snapshot[cursor : cursor + thought_slots]
        )
        cursor += thought_slots
        input_lifecycle_present_host = tuple(
            bool(value) for value in control_snapshot[cursor : cursor + thought_slots]
        )
        cursor += thought_slots
        equilibrium = bool(control_snapshot[cursor])
        cursor += 1
        display_ids_host = tuple(
            int(value) for value in control_snapshot[cursor : cursor + display_length]
        )
        cursor += display_length
        previous_display_ids_host = tuple(
            int(value) for value in control_snapshot[cursor : cursor + display_length]
        )

        if len(sample.input_runtime_cell_ids) != thought_slots:
            raise ValueError("training step runtime cell identity does not match thought geometry")
        runtime_cell_ids = list(sample.input_runtime_cell_ids)
        next_cell_serial = sample.input_next_cell_serial
        existing_runtime_ids = {cell_id for cell_id in runtime_cell_ids if cell_id is not None}
        for slot, (occupied_now, occupied_before) in enumerate(
            zip(occupancy_host, previous_occupancy_host, strict=True)
        ):
            if not occupied_now or occupied_before:
                continue
            while f"c{next_cell_serial}" in existing_runtime_ids:
                next_cell_serial += 1
            runtime_cell_id = f"c{next_cell_serial}"
            runtime_cell_ids[slot] = runtime_cell_id
            existing_runtime_ids.add(runtime_cell_id)
            next_cell_serial += 1

        try:
            eos_index = display_ids_host.index(self.tensorizer.eos_token_id)
        except ValueError:
            eos_index = -1
        display_active_length = eos_index + 1 if eos_index >= 0 else display_length

        (
            active_binding_ids,
            executable_binding_ids,
            binding_routes,
        ) = self.tensorizer.predicted_binding_state(
            example,
            sample.target_step,
            runtime_cell_ids=tuple(runtime_cell_ids),
            live_slots=live_slots,
            display_active_length=display_active_length,
            output=output,
            batch_index=batch_index,
        )
        prior_routes = {route.need_id: route for route in sample.input_binding_routes}
        carried_observations = dict(sample.binding_observation_steps)
        carried_validated = set(sample.terminal_validated_binding_ids)
        observation_steps: dict[str, int] = {}
        terminal_validated: set[str] = set()
        for route in binding_routes:
            previous_route = prior_routes.get(route.need_id)
            same_work = previous_route is not None and (
                not previous_route.work_key
                or not route.work_key
                or previous_route.work_key == route.work_key
            )
            if not same_work:
                continue
            if route.need_id in carried_observations:
                observation_steps[route.need_id] = carried_observations[route.need_id]
            if route.need_id in carried_validated:
                terminal_validated.add(route.need_id)
        observed_binding_ids = set(observation_steps)
        waiting_cells: set[str] = set()
        available_cells: set[str] = set()
        for route in binding_routes:
            if not route.runtime_active:
                continue
            destination = (
                available_cells if route.need_id in observed_binding_ids else waiting_cells
            )
            destination.update(target.identifier for target in route.target_cells)
        final_lifecycle_host = [0] * thought_slots
        for slot in range(thought_slots):
            if not occupancy_host[slot]:
                continue
            cell_id = runtime_cell_ids[slot]
            if cell_id is None:
                raise ValueError("occupied rollout slot is missing runtime cell identity")
            proposed = MODELED_LIFECYCLES[lifecycle_host[slot]]
            if not previous_occupancy_host[slot]:
                resolved = (
                    CellLifecycle.WAITING
                    if proposed is CellLifecycle.WAITING and cell_id in waiting_cells
                    else CellLifecycle.ACTIVE
                )
            else:
                current = (
                    MODELED_LIFECYCLES[input_lifecycle_host[slot]]
                    if input_lifecycle_present_host[slot]
                    else CellLifecycle.ACTIVE
                )
                reopen = revision_host[slot] == int(RevisionAction.REOPEN)
                resolved = LifecycleTransitionController.resolve(
                    cell_id=cell_id,
                    current=current,
                    proposed=proposed,
                    signals=LifecycleTransitionSignals(
                        waiting_cells=frozenset(waiting_cells),
                        available_cells=frozenset(available_cells),
                        reopen_cells=frozenset((cell_id,)) if reopen else frozenset(),
                    ),
                )
            final_lifecycle_host[slot] = MODELED_LIFECYCLES.index(resolved)

        final_lifecycle_indices = torch.tensor(
            (final_lifecycle_host,),
            device=lifecycle_indices.device,
            dtype=torch.long,
        )
        lifecycle_features = F.one_hot(
            final_lifecycle_indices,
            num_classes=self.adapter.config.num_lifecycles,
        ).to(dtype=sample.batch.role_features.dtype)
        lifecycle_features = lifecycle_features * occupancy.to(
            dtype=lifecycle_features.dtype
        )

        retired_at = dict(sample.input_retired_at)
        occupied_ids = {cell_id for cell_id in runtime_cell_ids if cell_id is not None}
        retired_at = {
            cell_id: retired_step
            for cell_id, retired_step in retired_at.items()
            if cell_id in occupied_ids
        }
        for slot in range(thought_slots):
            if not occupancy_host[slot]:
                continue
            cell_id = runtime_cell_ids[slot]
            if cell_id is None:
                raise ValueError("occupied rollout slot is missing runtime cell identity")
            if final_lifecycle_host[slot] == retired_index:
                retired_at.setdefault(cell_id, sample.target_step)
            else:
                retired_at.pop(cell_id, None)
        input_noise = input_batch.local_noise[batch_index : batch_index + 1, slot_slice]
        base_noise = torch.where(
            previous_occupancy,
            input_noise,
            torch.ones_like(input_noise),
        )
        local_noise = (
            base_noise + output.noise_delta[batch_index : batch_index + 1, slot_slice].detach()
        ).clamp(0.0, 1.0)
        local_noise = local_noise * occupancy.to(dtype=local_noise.dtype)

        display_unresolved = any(
            token_id == self.adapter.mask_token_id
            for token_id in display_ids_host[:display_active_length]
        )
        display_stable = display_ids_host == previous_display_ids_host
        display_has_boundary = eos_index >= 0
        display_nonempty = display_has_boundary and eos_index > 0
        converged = (
            equilibrium
            and not display_unresolved
            and display_stable
            and display_has_boundary
            and display_nonempty
        )
        unresolved_binding = any(
            route.runtime_active and route.need_id not in observed_binding_ids
            for route in binding_routes
        )
        terminal_validated_ids = frozenset(terminal_validated)
        streamable_sources = {
            str(descriptor.get("name", ""))
            for descriptor in example.source_descriptors
            if bool(descriptor.get("streamable", False))
        }
        # ALWAYS is refresh-due on every runtime step. Teacher trajectories using
        # MAX_AGE are rejected when rollout windows are built because JSONL trajectories
        # do not carry wall-clock time; an out-of-distribution MAX_AGE prediction is
        # therefore treated as not yet due rather than inventing elapsed seconds.
        # Streaming sources are validated by stream queue state in the runtime, so they
        # do not launch an extra terminal refresh.
        pending_terminal_refresh = any(
            route.runtime_active
            and route.need_id in observed_binding_ids
            and route.freshness is FreshnessDemand.ALWAYS
            and route.source not in streamable_sources
            and route.need_id not in terminal_validated_ids
            for route in binding_routes
        )
        terminal = converged and not unresolved_binding and not pending_terminal_refresh
        quiescent = (equilibrium and unresolved_binding) or (converged and pending_terminal_refresh)

        rollout_semantic = output.thought_semantic[
            batch_index : batch_index + 1, slot_slice
        ].detach()
        self.tensorizer.text_encoder.validate_semantic_state(rollout_semantic)
        return CIDRolloutState(
            thought_semantic=rollout_semantic,
            thought_ids=(
                output.thought_ids[batch_index : batch_index + 1, slot_slice].detach()
                if output.thought_ids is not None else None
            ),
            role_features=torch.sigmoid(
                output.role_logits[batch_index : batch_index + 1, slot_slice].float()
            ).detach(),
            uncertainty=output.uncertainty[batch_index : batch_index + 1, slot_slice].detach(),
            lifecycle_features=lifecycle_features.detach(),
            slot_occupancy=occupancy.to(dtype=sample.batch.slot_occupancy.dtype).detach(),
            local_noise=local_noise.detach(),
            display_ids=display_ids.detach(),
            display_revision_controller=revision_controller,
            runtime_cell_ids=tuple(runtime_cell_ids),
            next_cell_serial=next_cell_serial,
            display_noise_level=denoising_noise_level(
                sample.next_diffusion_step, self.config.rollout_denoising_steps
            ),
            diffusion_step=sample.next_diffusion_step,
            active_binding_ids=active_binding_ids,
            executable_binding_ids=executable_binding_ids,
            binding_routes=binding_routes,
            binding_observation_steps=tuple(sorted(observation_steps.items())),
            replay_observation_steps=sample.replay_observation_steps,
            terminal_validated_binding_ids=tuple(sorted(terminal_validated_ids)),
            promoted_fact_texts=sample.promoted_fact_texts,
            retired_at=tuple(sorted(retired_at.items())),
            equilibrium=equilibrium,
            converged=converged,
            quiescent=quiescent,
            terminal=terminal,
        )

    def train_examples(
        self,
        examples: tuple[TrajectoryExample, ...],
        *,
        epochs: int = 1,
        shuffle: bool = True,
    ) -> CIDTrainReport:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        transitions = trajectory_transitions(examples)
        if not transitions:
            raise ValueError("training data contains no adjacent thought transitions")
        return self.train_transitions(transitions, epochs=epochs, shuffle=shuffle)

    def train_rollout_windows(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        *,
        epochs: int = 1,
        shuffle: bool = True,
        preserve_order: bool = False,
        physical_micro_batch_size: int | None = None,
        progress_every_optimizer_steps: int | None = None,
        progress_callback: Callable[[CIDTrainProgress], None] | None = None,
        indexed_data_path: str | Path | None = None,
    ) -> CIDTrainReport:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if not windows:
            raise ValueError("training data contains no rollout windows")
        if progress_callback is not None and progress_every_optimizer_steps is None:
            raise ValueError("progress callback requires progress_every_optimizer_steps")
        if progress_every_optimizer_steps is not None and progress_every_optimizer_steps <= 0:
            raise ValueError("progress_every_optimizer_steps must be positive")
        total_loss = 0.0
        total_raw_loss = 0.0
        total_transitions = 0
        total_component_sums: dict[str, Tensor] = {}
        start_optimizer_steps = self.state.optimizer_steps
        progress_loss = 0.0
        progress_raw_loss = 0.0
        progress_transitions = 0
        progress_component_sums: dict[str, Tensor] = {}
        next_progress_step = None
        if progress_callback is not None and progress_every_optimizer_steps is not None:
            next_progress_step = (
                self.state.optimizer_steps // progress_every_optimizer_steps + 1
            ) * progress_every_optimizer_steps

        def emit_progress_if_due() -> None:
            nonlocal progress_loss, progress_raw_loss, progress_transitions, next_progress_step
            nonlocal progress_component_sums
            if (
                progress_callback is None
                or progress_every_optimizer_steps is None
                or next_progress_step is None
                or self.state.optimizer_steps < next_progress_step
            ):
                return
            mean_loss = progress_loss / progress_transitions if progress_transitions else 0.0
            raw_mean_loss = (
                progress_raw_loss / progress_transitions if progress_transitions else 0.0
            )
            component_mean_losses = (
                _metric_tensor_means(progress_component_sums, progress_transitions)
                if progress_transitions
                else {}
            )
            progress_callback(
                CIDTrainProgress(
                    transitions=progress_transitions,
                    optimizer_steps=self.state.optimizer_steps,
                    mean_loss=mean_loss,
                    raw_mean_loss=raw_mean_loss,
                    rollout_windows_seen_in_epoch=self.state.rollout_windows_seen_in_epoch,
                    learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                    component_mean_losses=component_mean_losses,
                )
            )
            progress_loss = 0.0
            progress_raw_loss = 0.0
            progress_transitions = 0
            progress_component_sums = {}
            while next_progress_step <= self.state.optimizer_steps:
                next_progress_step += progress_every_optimizer_steps

        for _ in range(epochs):
            rollout_probability = self.rollout_probability()
            microbatches = self._rollout_microbatches(
                windows, shuffle=shuffle, preserve_order=preserve_order
            )
            for microbatch_index, microbatch in enumerate(microbatches):
                # Keep the shuffled rollout schedule as compact JSONL offsets.
                # Materializing a complete 9GB trajectory dataset once per DDP
                # rank inflated the 4-rank host working set beyond 390 GiB.
                # The data consumed by each optimizer microbatch is identical,
                # but only those examples remain live during its update.
                if indexed_data_path is not None:
                    microbatch = materialize_indexed_rollout_windows(
                        indexed_data_path, microbatch
                    )
                (
                    loss_sum,
                    raw_loss_sum,
                    transitions,
                    component_sums,
                ) = self._train_rollout_microbatch_with_metrics(
                    microbatch,
                    rollout_probability=rollout_probability,
                    physical_micro_batch_size=physical_micro_batch_size,
                    force_gradient_sync=microbatch_index == len(microbatches) - 1,
                )
                total_loss += loss_sum
                total_raw_loss += raw_loss_sum
                total_transitions += transitions
                progress_loss += loss_sum
                progress_raw_loss += raw_loss_sum
                progress_transitions += transitions
                _accumulate_metric_tensors(total_component_sums, component_sums)
                _accumulate_metric_tensors(progress_component_sums, component_sums)
                self.state = CIDTrainerState(
                    transitions_seen=self.state.transitions_seen,
                    optimizer_steps=self.state.optimizer_steps,
                    epochs_completed=self.state.epochs_completed,
                    rollout_windows_seen_in_epoch=(
                        self.state.rollout_windows_seen_in_epoch + len(microbatch)
                    ),
                )
                emit_progress_if_due()
            self.flush()
            emit_progress_if_due()
            self.state = CIDTrainerState(
                transitions_seen=self.state.transitions_seen,
                optimizer_steps=self.state.optimizer_steps,
                epochs_completed=self.state.epochs_completed + 1,
                rollout_windows_seen_in_epoch=0,
            )
        return CIDTrainReport(
            transitions=total_transitions,
            optimizer_steps=self.state.optimizer_steps - start_optimizer_steps,
            mean_loss=total_loss / total_transitions if total_transitions else 0.0,
            raw_mean_loss=total_raw_loss / total_transitions if total_transitions else 0.0,
            component_mean_losses=(
                _metric_tensor_means(total_component_sums, total_transitions)
                if total_component_sums
                else {name: 0.0 for name in CID_LOSS_COMPONENT_NAMES}
            ),
        )

    def evaluate_rollout_windows(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        *,
        seed: int,
        rollout_probability: float = 0.0,
        need_threshold: float = 0.6,
    ) -> CIDTrainReport:
        """Evaluate a deterministic diffusion objective without mutating training state.

        ``rollout_probability=0`` is the comparable teacher-forced objective. Setting it to 1
        feeds every non-initial step from the model's own prior prediction, exposing state drift
        that teacher-forced loss cannot reveal.
        """

        if not windows:
            raise ValueError("validation data contains no rollout windows")
        if self._pending_accumulation:
            raise RuntimeError("flush accumulated gradients before validation")
        if not 0.0 <= rollout_probability <= 1.0:
            raise ValueError("rollout_probability must be in [0, 1]")
        if not 0.0 <= need_threshold <= 1.0:
            raise ValueError("need_threshold must be in [0, 1]")

        generator_state = self.generator.get_state().cpu()
        shuffle_state = self.shuffle_rng.getstate()
        was_training = self.forward_model.training
        total_loss = 0.0
        total_raw_loss = 0.0
        total_transitions = 0
        component_sums: dict[str, Tensor] = {}
        metric_zero = torch.zeros(
            (),
            dtype=torch.float32,
            device=self.tensorizer.text_encoder.device,
        )
        behavior_counts: dict[str, Tensor] = {
            name: metric_zero.clone() for name in CID_BEHAVIOR_COUNT_NAMES
        }
        try:
            self.generator.manual_seed(seed)
            self.shuffle_rng.seed(seed)
            self.forward_model.eval()
            with torch.no_grad():
                microbatches = self._rollout_microbatches(
                    windows, shuffle=False, preserve_order=True
                )
                for microbatch in microbatches:
                    lengths = {len(window.source_steps) for window in microbatch}
                    if len(lengths) != 1:
                        raise ValueError("validation micro-batch windows must have the same length")
                    loss_weights = {window.loss_weight for window in microbatch}
                    if len(loss_weights) != 1:
                        raise ValueError(
                            "validation micro-batch windows must have the same loss_weight"
                        )
                    loss_weight = next(iter(loss_weights))
                    rollout_states: list[CIDRolloutState | None] = [None] * len(microbatch)
                    failed_rollout_rows = [False] * len(microbatch)
                    rollout_length = next(iter(lengths))
                    for offset in range(rollout_length):
                        use_rollout_flags, execute_rows, advance_state = self._rollout_step_plan(
                            microbatch,
                            offset,
                            rollout_states,
                            rollout_probability=rollout_probability,
                        )
                        execute_rows = list(execute_rows)
                        advance_state = list(advance_state)
                        samples: list[CIDTrainingStep] = []
                        for index, window in enumerate(microbatch):
                            timestep = self._sample_timestep(language_sft=window.is_language_sft)
                            use_rollout = (
                                use_rollout_flags[index] and not failed_rollout_rows[index]
                            )
                            if failed_rollout_rows[index]:
                                execute_rows[index] = False
                                advance_state[index] = False
                            if use_rollout and execute_rows[index]:
                                behavior_counts["rollout_transition_total"] += 1.0
                            generator_state_before_rollout = (
                                self.generator.get_state().cpu() if use_rollout else None
                            )
                            try:
                                sample = self.tensorizer.tensorize(
                                    window.example,
                                    window.source_steps[offset],
                                    timestep=timestep,
                                    generator=self.generator,
                                    rollout_state=(rollout_states[index] if use_rollout else None),
                                    rollout_denoising_steps=self.config.rollout_denoising_steps,
                                )
                            except CIDRolloutRecoveryError:
                                if not use_rollout or not execute_rows[index]:
                                    raise
                                # This is a model-behavior failure, not a validation-system
                                # failure. Mask this row from the failed transition onward while
                                # keeping a teacher-forced placeholder for distributed collation.
                                assert generator_state_before_rollout is not None
                                self.generator.set_state(generator_state_before_rollout)
                                behavior_counts["rollout_recovery_failures"] += 1.0
                                failed_rollout_rows[index] = True
                                execute_rows[index] = False
                                advance_state[index] = False
                                sample = self.tensorizer.tensorize(
                                    window.example,
                                    window.source_steps[offset],
                                    timestep=timestep,
                                    generator=self.generator,
                                    rollout_state=None,
                                    rollout_denoising_steps=self.config.rollout_denoising_steps,
                                )
                            samples.append(sample)
                        samples_tuple = tuple(samples)
                        batch_size = sum(execute_rows)
                        global_batch_size = self._distributed_global_batch_size(batch_size)
                        if global_batch_size == 0:
                            continue
                        training_batch = collate_training_steps(
                            samples_tuple, pad_token_id=int(self.pad_token_id)
                        )
                        batch_mask = torch.tensor(
                            execute_rows,
                            dtype=torch.bool,
                            device=training_batch.batch.thought_semantic.device,
                        )
                        training_batch.batch.sample_mask = batch_mask
                        output = self.forward_model(training_batch.batch)
                        losses = cid_loss(output, training_batch.targets, batch_mask=batch_mask)
                        if not bool(torch.isfinite(losses.total)):
                            names = ", ".join(training_batch.example_ids)
                            raise FloatingPointError(
                                f"non-finite CID validation loss for micro-batch: {names}"
                            )
                        raw_loss = float(losses.total.detach().float()) * batch_size
                        total_raw_loss += raw_loss
                        total_loss += raw_loss * loss_weight
                        total_transitions += batch_size
                        _accumulate_metric_tensors(
                            component_sums,
                            _cid_loss_component_values(losses),
                            scale=batch_size,
                        )
                        materialized_display_ids = training_batch.batch.display_ids.clone()
                        materialized_display_targets = torch.full_like(
                            training_batch.targets.display_ids,
                            -100,
                        )
                        for row_index, sample in enumerate(samples_tuple):
                            if not execute_rows[row_index]:
                                continue
                            display_length = sample.batch.display_ids.shape[1]
                            materialized_display_ids[
                                row_index : row_index + 1, :display_length
                            ] = (
                                self.tensorizer.native_decoder.refine(
                                    training_batch.batch.display_ids[
                                        row_index : row_index + 1, :display_length
                                    ],
                                    output.display_logits[
                                        row_index : row_index + 1, :display_length
                                    ],
                                    repetition_score_multiplier=(
                                        self.config.rollout_display_repetition_score_multiplier
                                    ),
                                )
                                if self.tensorizer.native_decoder is not None
                                else self.tensorizer.scheduler.refine_display(
                                    training_batch.batch.display_ids[
                                        row_index : row_index + 1, :display_length
                                    ],
                                    output.display_logits[
                                        row_index : row_index + 1, :display_length
                                    ],
                                    reveal_fraction=denoising_reveal_fraction(
                                        sample.diffusion_step,
                                        self.config.rollout_denoising_steps,
                                    ),
                                    revision_fraction=self.config.rollout_display_revision_fraction,
                                    revision_margin=self.config.rollout_display_revision_margin,
                                    repetition_score_multiplier=(
                                        self.config.rollout_display_repetition_score_multiplier
                                    ),
                                )
                            )
                            example = microbatch[row_index].example
                            if not isinstance(example, TrajectoryExample):
                                raise TypeError(
                                    "validation rollout windows must materialize "
                                    "trajectory examples"
                                )
                            target_text = self.tensorizer._display_text(
                                example,
                                sample.target_step,
                            )
                            target_text_ids = self.tensorizer._encode_display_text(target_text)
                            target_length = target_text_ids.shape[1]
                            if target_length >= display_length:
                                raise ValueError(
                                    "validation target display exceeds its physical canvas"
                                )
                            materialized_display_targets[
                                row_index : row_index + 1, :display_length
                            ] = _materialized_complete_display_reference(
                                target_text_ids,
                                canvas_length=display_length,
                                mask_token_id=self.adapter.mask_token_id,
                                eos_token_id=self.tensorizer.eos_token_id,
                            )
                        _accumulate_metric_tensors(
                            behavior_counts,
                            _cid_behavior_counts(
                                output,
                                training_batch.targets,
                                need_threshold=need_threshold,
                                batch_mask=batch_mask,
                                materialized_display_ids=materialized_display_ids,
                                materialized_display_targets=materialized_display_targets,
                            ),
                        )
                        if offset + 1 < rollout_length and rollout_probability > 0.0:
                            next_states = list(rollout_states)
                            for index, sample in enumerate(samples_tuple):
                                if not advance_state[index]:
                                    continue
                                next_states[index] = self._rollout_state_from_prediction(
                                    sample,
                                    training_batch,
                                    output,
                                    example=microbatch[index].example,
                                    batch_index=index,
                                )
                            rollout_states = next_states
                        del output, training_batch, losses, samples, samples_tuple
        finally:
            self.generator.set_state(generator_state)
            self.shuffle_rng.setstate(shuffle_state)
            self.forward_model.train(was_training)

        return CIDTrainReport(
            transitions=total_transitions,
            optimizer_steps=0,
            mean_loss=total_loss / total_transitions if total_transitions else 0.0,
            raw_mean_loss=total_raw_loss / total_transitions if total_transitions else 0.0,
            component_mean_losses=(
                _metric_tensor_means(component_sums, total_transitions)
                if component_sums
                else {name: 0.0 for name in CID_LOSS_COMPONENT_NAMES}
            ),
            behavior_counts=_metric_tensor_values(behavior_counts),
        )

    def _rollout_microbatches(
        self,
        windows: tuple[CIDRolloutWindow, ...],
        *,
        shuffle: bool,
        preserve_order: bool,
    ) -> list[tuple[CIDRolloutWindow, ...]]:
        if preserve_order:
            microbatches: list[tuple[CIDRolloutWindow, ...]] = []
            current: list[CIDRolloutWindow] = []
            current_key: tuple[int, float, bool, bool, bool] | None = None
            for window in windows:
                key = (len(window.source_steps), window.loss_weight, window.is_language_sft,
                   window.native_revision_course, window.native_need_route)
                if current and (key != current_key or len(current) >= self.config.micro_batch_size):
                    microbatches.append(tuple(current))
                    current = []
                current.append(window)
                current_key = key
            if current:
                microbatches.append(tuple(current))
            return microbatches

        buckets: dict[tuple[int, float, bool, bool, bool], list[CIDRolloutWindow]] = {}
        for window in windows:
            key = (len(window.source_steps), window.loss_weight, window.is_language_sft,
                   window.native_revision_course, window.native_need_route)
            buckets.setdefault(key, []).append(window)
        microbatches = []
        for key in sorted(buckets):
            bucket = buckets[key]
            if shuffle:
                self.shuffle_rng.shuffle(bucket)
            for start in range(0, len(bucket), self.config.micro_batch_size):
                microbatches.append(tuple(bucket[start : start + self.config.micro_batch_size]))
        if shuffle:
            self.shuffle_rng.shuffle(microbatches)
        return microbatches

    def rollout_probability(self) -> float:
        if self.config.rollout_horizon <= 1:
            return 0.0
        completed = self.state.epochs_completed
        if completed < self.config.teacher_forcing_epochs:
            return 0.0
        if self.config.rollout_ramp_epochs == 0:
            return 1.0
        ramp_step = completed - self.config.teacher_forcing_epochs + 1
        return min(1.0, ramp_step / self.config.rollout_ramp_epochs)

    def train_transitions(
        self,
        transitions: tuple[tuple[TrajectoryExample, int], ...],
        *,
        epochs: int = 1,
        shuffle: bool = True,
    ) -> CIDTrainReport:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if not transitions:
            raise ValueError("training data contains no adjacent thought transitions")
        losses: list[float] = []
        start_optimizer_steps = self.state.optimizer_steps
        for _ in range(epochs):
            order = list(transitions)
            if shuffle:
                self.shuffle_rng.shuffle(order)
            starts = list(range(0, len(order), self.config.micro_batch_size))
            for batch_index, start in enumerate(starts):
                microbatch = tuple(order[start : start + self.config.micro_batch_size])
                loss = self.train_microbatch(
                    microbatch,
                    force_gradient_sync=batch_index == len(starts) - 1,
                )
                losses.extend([float(loss.total.detach().float())] * len(microbatch))
            self.state = CIDTrainerState(
                transitions_seen=self.state.transitions_seen,
                optimizer_steps=self.state.optimizer_steps,
                epochs_completed=self.state.epochs_completed + 1,
                rollout_windows_seen_in_epoch=self.state.rollout_windows_seen_in_epoch,
            )
        self.flush()
        mean_loss = sum(losses) / len(losses)
        return CIDTrainReport(
            transitions=len(losses),
            optimizer_steps=self.state.optimizer_steps - start_optimizer_steps,
            mean_loss=mean_loss,
            raw_mean_loss=mean_loss,
        )

    def reseed(self, seed: int) -> None:
        self.generator.manual_seed(seed)
        self.shuffle_rng.seed(seed)

    def local_rng_state(self) -> dict[str, Any]:
        return {
            "generator_state": self.generator.get_state().cpu(),
            "shuffle_state": self.shuffle_rng.getstate(),
        }

    def restore_local_rng_state(self, state: Mapping[str, Any]) -> None:
        self.generator.set_state(state["generator_state"])
        self.shuffle_rng.setstate(state["shuffle_state"])

    def flush(self) -> None:
        if self._pending_accumulation:
            self._optimizer_step()

    def local_progress_state(self) -> dict[str, Any]:
        if self._pending_accumulation:
            raise RuntimeError("flush accumulated gradients before exporting trainer state")
        return {
            "trainer_config": asdict(self.config),
            "trainer_state": asdict(self.state),
            "generator_state": self.generator.get_state().cpu(),
            "shuffle_state": self.shuffle_rng.getstate(),
            "data_order_version": self.data_order_version,
        }

    def restore_local_progress_state(self, state: Mapping[str, Any]) -> None:
        saved_config = dict(state["trainer_config"])
        saved_config.setdefault("semantic_pooling", "mean-v1")
        saved_config.setdefault("lr_schedule", "cosine")
        saved_config.setdefault("lr_decay_start_steps", 0)
        current_config = asdict(self.config)
        trainer_state = state["trainer_state"]
        if saved_config != current_config:
            saved_geometry = (
                int(saved_config.get("micro_batch_size", 1)),
                int(saved_config.get("gradient_accumulation_steps", 1)),
            )
            current_geometry = (
                int(current_config.get("micro_batch_size", 1)),
                int(current_config.get("gradient_accumulation_steps", 1)),
            )
            saved_without_geometry = dict(saved_config)
            current_without_geometry = dict(current_config)
            for key in ("micro_batch_size", "gradient_accumulation_steps"):
                saved_without_geometry.pop(key, None)
                current_without_geometry.pop(key, None)
            clean_epoch_boundary = int(
                trainer_state.get("rollout_windows_seen_in_epoch", 0)
            ) == 0
            equivalent_geometry = (
                saved_geometry[0] * saved_geometry[1]
                == current_geometry[0] * current_geometry[1]
            )
            if not (
                clean_epoch_boundary
                and equivalent_geometry
                and saved_without_geometry == current_without_geometry
            ):
                raise ValueError("checkpoint trainer configuration does not match this trainer")
        self.state = CIDTrainerState(
            transitions_seen=int(trainer_state["transitions_seen"]),
            optimizer_steps=int(trainer_state["optimizer_steps"]),
            epochs_completed=int(trainer_state.get("epochs_completed", 0)),
            rollout_windows_seen_in_epoch=int(
                trainer_state.get("rollout_windows_seen_in_epoch", 0)
            ),
        )
        self.generator.set_state(state["generator_state"])
        self.shuffle_rng.setstate(state["shuffle_state"])
        self.data_order_version = int(state.get("data_order_version", 1))
        self._pending_accumulation = 0
        self._pending_examples = 0
        self._pending_global_examples = 0
        self._pending_ddp_unsynced = False
        self._pending_fsdp_unsynced = False
        self._reduced_gradient_accumulator.clear()
        self.optimizer.zero_grad(set_to_none=True)

    def restore_portable_progress_state(
        self,
        state: Mapping[str, Any],
        *,
        seed: int,
    ) -> None:
        """Restore clean trainer progress after changing the data-parallel world size.

        Gradient accumulation is derived from world size in Stage B, so it is the only
        trainer setting allowed to change. Rank-local RNG streams cannot be preserved
        when ranks are added or removed; reseeding gives every new rank a deterministic
        continuation while model/optimizer state and the global data cursor remain exact.
        """

        saved_config = dict(state["trainer_config"])
        saved_config.setdefault("semantic_pooling", "mean-v1")
        saved_config.setdefault("lr_schedule", "cosine")
        saved_config.setdefault("lr_decay_start_steps", 0)
        saved_config.setdefault("rollout_display_repetition_score_multiplier", 1.0)
        current_config = asdict(self.config)
        saved_config["gradient_accumulation_steps"] = current_config["gradient_accumulation_steps"]
        saved_config["rollout_display_repetition_score_multiplier"] = current_config[
            "rollout_display_repetition_score_multiplier"
        ]
        if saved_config != current_config:
            raise ValueError("checkpoint trainer configuration does not match this trainer")
        trainer_state = state["trainer_state"]
        self.state = CIDTrainerState(
            transitions_seen=int(trainer_state["transitions_seen"]),
            optimizer_steps=int(trainer_state["optimizer_steps"]),
            epochs_completed=int(trainer_state.get("epochs_completed", 0)),
            rollout_windows_seen_in_epoch=0,
        )
        self._pending_accumulation = 0
        self._pending_examples = 0
        self._pending_global_examples = 0
        self._pending_ddp_unsynced = False
        self._pending_fsdp_unsynced = False
        self._reduced_gradient_accumulator.clear()
        self._clear_stage_a_gradient_stash()
        self._stage_a_manual_sync_required = False
        self.data_order_version = int(state.get("data_order_version", 1))
        self.optimizer.zero_grad(set_to_none=True)
        self.reseed(seed)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        dataset_sha256: str | None = None,
        include_optimizer_state: bool = True,
        epoch_progress: Mapping[str, Any] | None = None,
    ) -> None:
        self.prepare_checkpoint()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        trainable_state = {
            name: parameter.detach().cpu().clone() for name, parameter in self._trainable
        }
        gradient_state = self._combined_gradient_state()
        payload = {
            "format_version": self.CHECKPOINT_VERSION,
            "neural_contract_version": CID_NEURAL_CONTRACT_VERSION,
            "supervision_contract_version": CID_SUPERVISION_CONTRACT_VERSION,
            "trainer_config": asdict(self.config),
            "trainer_state": asdict(self.state),
            "adapter_config": asdict(self.adapter.config),
            "backbone": {
                "model_type": str(self.adapter.backbone.config.model_type),
                "hidden_size": self.adapter.d_model,
                "vocab_size": self.adapter.vocab_size,
                "mask_token_id": self.adapter.mask_token_id,
                "identity": getattr(self.adapter, "_cid_backbone_identity", None),
            },
            "trainable_names": self.trainable_parameter_names,
            "model_state": trainable_state,
            "optimizer_state": (
                self.optimizer.state_dict() if include_optimizer_state else None
            ),
            "optimizer_parameter_names": (
                _optimizer_parameter_names(self.optimizer, self._trainable)
                if include_optimizer_state
                else None
            ),
            "generator_state": self.generator.get_state().cpu(),
            "shuffle_state": self.shuffle_rng.getstate(),
            "gradient_state": gradient_state,
            "pending_accumulation": self._pending_accumulation,
            "pending_examples": self._pending_examples,
            "pending_global_examples": self._pending_global_examples,
            "world_size": (
                torch.distributed.get_world_size()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 1
            ),
            "data_order_version": self.data_order_version,
            "dataset_sha256": dataset_sha256,
            "tokenizer_identity": tokenizer_source_identity(self.tensorizer.tokenizer),
        }
        if epoch_progress is not None:
            payload["epoch_progress"] = dict(epoch_progress)
        semantic_snapshot = _trainer_frozen_semantic_snapshot(self)
        if semantic_snapshot is not None:
            payload["semantic_embedding_snapshot"] = semantic_snapshot
        temporary = destination.with_name(f".{destination.name}.tmp")
        torch.save(payload, temporary)
        temporary.replace(destination)

    def prepare_checkpoint(self) -> None:
        """Make pending Stage A gradient state safe to serialize on one rank.

        DDP accumulation can leave locally accumulated gradients unsynchronized between
        optimizer steps.  In distributed training every rank must call this method before
        only rank 0 serializes a checkpoint, otherwise rank 0 enters gradient all-reduces
        that its peers never join and the collective sequence diverges.
        """

        if self._stage_a_stash_has_data():
            self._restore_stage_a_gradients_from_cpu()
        if self._pending_ddp_unsynced:
            self._sync_pending_stage_a_ddp_gradients()

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        expected_dataset_sha256: str | None = None,
        allow_partial_world_size_change: bool = False,
    ) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("format_version") not in self.SUPPORTED_CHECKPOINT_VERSIONS:
            raise ValueError("unsupported CID trainer checkpoint version")
        if checkpoint.get("neural_contract_version") != CID_NEURAL_CONTRACT_VERSION:
            raise ValueError("CID trainer checkpoint neural contract is incompatible")
        if checkpoint.get("supervision_contract_version") != CID_SUPERVISION_CONTRACT_VERSION:
            raise ValueError(
                "CID training checkpoint uses incompatible Need/Display supervision; "
                "start a fresh Stage A/B run instead of resuming old optimizer state"
            )
        if (
            expected_dataset_sha256 is not None
            and checkpoint.get("dataset_sha256") != expected_dataset_sha256
        ):
            raise ValueError("CID trainer checkpoint dataset SHA-256 does not match training data")
        trainer_state = checkpoint.get("trainer_state", {})
        saved_world_size = checkpoint.get("world_size")
        current_world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        partial_epoch = int(trainer_state.get("rollout_windows_seen_in_epoch", 0)) > 0
        partial_world_size_change = bool(
            partial_epoch
            and saved_world_size is not None
            and int(saved_world_size) != current_world_size
        )
        portable_partial_resume = bool(
            allow_partial_world_size_change
            and partial_world_size_change
            and int(checkpoint.get("data_order_version", 1)) >= 4
        )
        if partial_epoch:
            if saved_world_size is None:
                raise ValueError(
                    "partial-epoch checkpoint does not record its world size; resume from an "
                    "epoch-boundary checkpoint instead"
                )
            if int(saved_world_size) != current_world_size and not portable_partial_resume:
                raise ValueError(
                    "partial-epoch checkpoint world size does not match the current training "
                    "world size; resume from an epoch-boundary checkpoint before changing ranks"
                )
        saved_trainer_config = dict(checkpoint["trainer_config"])
        saved_trainer_config.setdefault("semantic_pooling", "mean-v1")
        saved_trainer_config.setdefault("rollout_display_repetition_score_multiplier", 1.0)
        current_trainer_config = asdict(self.config)
        world_size_changed = (
            saved_world_size is not None and int(saved_world_size) != current_world_size
        )
        if saved_trainer_config != current_trainer_config or world_size_changed:
            saved_geometry = (
                int(saved_trainer_config.get("micro_batch_size", 1)),
                int(saved_trainer_config.get("gradient_accumulation_steps", 1)),
            )
            current_geometry = (
                int(current_trainer_config.get("micro_batch_size", 1)),
                int(current_trainer_config.get("gradient_accumulation_steps", 1)),
            )
            saved_without_geometry = dict(saved_trainer_config)
            current_without_geometry = dict(current_trainer_config)
            for key in ("micro_batch_size", "gradient_accumulation_steps"):
                saved_without_geometry.pop(key, None)
                current_without_geometry.pop(key, None)
            clean_epoch_boundary = (
                int(trainer_state.get("rollout_windows_seen_in_epoch", 0)) == 0
                and int(checkpoint.get("pending_accumulation", 0)) == 0
                and int(checkpoint.get("pending_examples", 0)) == 0
                and int(checkpoint.get("pending_global_examples", 0)) == 0
            )
            if clean_epoch_boundary:
                saved_without_geometry.pop(
                    "rollout_display_repetition_score_multiplier", None
                )
                current_without_geometry.pop(
                    "rollout_display_repetition_score_multiplier", None
                )
            if saved_world_size is None:
                # Legacy epoch-boundary checkpoints predate world-size metadata. Preserve their
                # historical local-geometry compatibility rule; partial-epoch legacy checkpoints
                # are rejected above because their global data cursor cannot be reconstructed.
                equivalent_geometry = (
                    saved_geometry[0] * saved_geometry[1]
                    == current_geometry[0] * current_geometry[1]
                )
            else:
                equivalent_geometry = (
                    saved_geometry[0] * saved_geometry[1] * int(saved_world_size)
                    == current_geometry[0] * current_geometry[1] * current_world_size
                )
            if not (
                (clean_epoch_boundary or portable_partial_resume)
                and equivalent_geometry
                and saved_without_geometry == current_without_geometry
            ):
                raise ValueError("checkpoint trainer configuration does not match this trainer")
        if not _adapter_config_matches(checkpoint["adapter_config"], self.adapter.config):
            raise ValueError("checkpoint CID adapter configuration does not match this adapter")
        if tuple(checkpoint["trainable_names"]) != self.trainable_parameter_names:
            raise ValueError("checkpoint trainable parameter set does not match this adapter")
        backbone = checkpoint["backbone"]
        if (
            int(backbone["hidden_size"]) != self.adapter.d_model
            or int(backbone["vocab_size"]) != self.adapter.vocab_size
            or str(backbone["model_type"]) != str(self.adapter.backbone.config.model_type)
            or int(backbone.get("mask_token_id", self.adapter.mask_token_id))
            != self.adapter.mask_token_id
            or not backbone_identity_matches(
                self.adapter,
                backbone.get("identity"),
            )
        ):
            raise ValueError("checkpoint backbone geometry does not match this adapter")
        _validate_tokenizer_identity(
            checkpoint.get("tokenizer_identity"),
            self.tensorizer.tokenizer,
        )

        saved_state = checkpoint["model_state"]
        with torch.no_grad():
            for name, parameter in self._trainable:
                parameter.copy_(
                    saved_state[name].to(device=parameter.device, dtype=parameter.dtype)
                )
        optimizer_state = checkpoint.get("optimizer_state")
        if optimizer_state is not None:
            saved_optimizer_names = checkpoint.get("optimizer_parameter_names")
            load_optimizer_state_by_parameter_name(
                self.optimizer,
                optimizer_state,
                self._trainable,
                saved_parameter_names=(
                    tuple(tuple(str(name) for name in group) for group in saved_optimizer_names)
                    if saved_optimizer_names is not None
                    else None
                ),
            )
        semantic_snapshot = checkpoint.get("semantic_embedding_snapshot")
        if semantic_snapshot is not None:
            current_encoder = self.tensorizer.text_encoder
            restored_encoder = ILLaDATextEncoder.from_frozen_snapshot_state(
                self.adapter,
                self.tensorizer.tokenizer,
                semantic_snapshot,
                device=current_encoder.device,
                embedding_device=current_encoder.embedding_device,
            )
            if restored_encoder.pooling_mode != self.config.semantic_pooling:
                raise ValueError(
                    "checkpoint frozen semantic snapshot pooling does not match "
                    "trainer configuration"
                )
            self.tensorizer.text_encoder = restored_encoder
        self.generator.set_state(checkpoint["generator_state"])
        self.shuffle_rng.setstate(checkpoint["shuffle_state"])
        self.data_order_version = int(checkpoint.get("data_order_version", 1))
        state = checkpoint["trainer_state"]
        self.state = CIDTrainerState(
            transitions_seen=int(state["transitions_seen"]),
            optimizer_steps=int(state["optimizer_steps"]),
            epochs_completed=int(state.get("epochs_completed", 0)),
            rollout_windows_seen_in_epoch=(
                0
                if portable_partial_resume
                else int(state.get("rollout_windows_seen_in_epoch", 0))
            ),
        )
        self.optimizer.zero_grad(set_to_none=True)
        self._reduced_gradient_accumulator.clear()
        self._clear_stage_a_gradient_stash()
        self._stage_a_manual_sync_required = False
        self._pending_accumulation = int(checkpoint.get("pending_accumulation", 0))
        self._pending_examples = int(checkpoint.get("pending_examples", 0))
        saved_global_examples = checkpoint.get("pending_global_examples")
        if saved_global_examples is None:
            world_size = (
                torch.distributed.get_world_size()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 1
            )
            saved_global_examples = self._pending_examples * world_size
        self._pending_global_examples = int(saved_global_examples)
        gradient_state = checkpoint.get("gradient_state", {})
        gradient_world_size_scale = (
            float(saved_world_size) / float(current_world_size)
            if portable_partial_resume and gradient_state
            else 1.0
        )
        parameters = dict(self._trainable)
        stage_a_cpu_stash_resume = bool(
            getattr(self.forward_model, "_cid_stage_a_ddp", False)
            and self.cpu_gradient_stash_threshold_tokens is not None
        )
        for name, saved in gradient_state.items():
            parameter = parameters[name]
            if stage_a_cpu_stash_resume:
                restored_gradient = saved.detach().to(
                    device="cpu",
                    dtype=parameter.dtype,
                    copy=True,
                )
                if gradient_world_size_scale != 1.0:
                    restored_gradient.mul_(gradient_world_size_scale)
                self._stage_a_cpu_gradient_accumulator[name] = restored_gradient
            else:
                restored_gradient = saved.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
                if gradient_world_size_scale != 1.0:
                    restored_gradient.mul_(gradient_world_size_scale)
                parameter.grad = restored_gradient
        if self._pending_accumulation == 0 and (
            self._pending_examples or self._pending_global_examples or gradient_state
        ):
            raise ValueError("checkpoint contains gradients without pending accumulation")
        if self._pending_accumulation > 0 and (
            self._pending_examples < 0 or self._pending_global_examples <= 0
        ):
            raise ValueError("checkpoint pending accumulation has an invalid example count")
        self._pending_ddp_unsynced = False
        self._pending_fsdp_unsynced = False
        return {
            "world_size": saved_world_size,
            "trainer_state": dict(trainer_state),
            "data_order_version": int(checkpoint.get("data_order_version", 1)),
            "epoch_progress": checkpoint.get("epoch_progress"),
        }

    def _stable_gradient_l2_norm(
        self,
        named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
    ) -> tuple[float, list[tuple[float, str]]]:
        """Compute an overflow-resistant L2 norm for finite gradients."""

        total_norm = 0.0
        maxima: list[tuple[float, str]] = []
        for name, parameter in named_parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            max_abs = float(gradient.detach().abs().max().float().cpu())
            maxima.append((max_abs, name))
            if max_abs == 0.0:
                continue
            normalized = gradient.detach().to(dtype=torch.float32, copy=True)
            normalized.div_(max_abs)
            normalized_norm = float(torch.linalg.vector_norm(normalized).cpu())
            del normalized
            total_norm = math.hypot(total_norm, max_abs * normalized_norm)
        maxima.sort(reverse=True)
        return total_norm, maxima

    def _gradient_failure_diagnostics(
        self,
        named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
    ) -> tuple[bool, tuple[str, ...]]:
        finite_checks: list[Tensor] = []
        finite_names: list[str] = []
        for name, parameter in named_parameters:
            if parameter.grad is None:
                continue
            finite_checks.append(torch.isfinite(parameter.grad.detach()).all())
            finite_names.append(name)
        if not finite_checks:
            return True, ()
        finite_values = torch.stack(finite_checks).detach().cpu().tolist()
        offending = tuple(
            name
            for name, finite in zip(finite_names, finite_values, strict=True)
            if not finite
        )
        return not offending, offending

    def _emit_gradient_diagnostic(
        self,
        *,
        reported_gradient_norm: float,
        elementwise_finite: bool,
        offending_parameters: tuple[str, ...],
        stable_gradient_norm: float | None = None,
        largest_gradient_maxima: list[tuple[float, str]] | None = None,
        recovered: bool = False,
        stage: str = "post_sync",
    ) -> None:
        if not self._gradient_diagnostics_enabled and not recovered:
            return
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        payload = {
            "rank": rank,
            "stage": stage,
            "next_optimizer_step": self.state.optimizer_steps + 1,
            "reported_gradient_norm": reported_gradient_norm,
            "elementwise_finite": elementwise_finite,
            "offending_parameters": list(offending_parameters[:16]),
            "stable_gradient_norm": stable_gradient_norm,
            "largest_gradient_maxima": [
                {"parameter": name, "max_abs": value}
                for value, name in (largest_gradient_maxima or [])[:12]
            ],
            "example_ids": list(self._pending_gradient_example_ids),
            "recovered": recovered,
        }
        print(
            "CID_GRADIENT_DIAGNOSTIC " + json.dumps(payload, sort_keys=True),
            flush=True,
        )

    def _optimizer_step(self) -> None:
        if self._stage_a_stash_has_data():
            self._restore_stage_a_gradients_from_cpu()
        if self._pending_ddp_unsynced and self._gradient_diagnostics_enabled:
            pre_sync_named_parameters = tuple(
                (name, parameter)
                for name, parameter in self._trainable
                if parameter.grad is not None
            )
            (
                local_pre_sync_finite,
                pre_sync_offending_parameters,
            ) = self._gradient_failure_diagnostics(pre_sync_named_parameters)
            pre_sync_flag = torch.tensor(
                int(local_pre_sync_finite),
                device=self.tensorizer.text_encoder.device,
                dtype=torch.int32,
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(
                    pre_sync_flag,
                    op=torch.distributed.ReduceOp.SUM,
                )
                global_pre_sync_finite = (
                    int(pre_sync_flag.item()) == torch.distributed.get_world_size()
                )
            else:
                global_pre_sync_finite = local_pre_sync_finite
            if not global_pre_sync_finite:
                self._emit_gradient_diagnostic(
                    reported_gradient_norm=float("nan"),
                    elementwise_finite=local_pre_sync_finite,
                    offending_parameters=pre_sync_offending_parameters,
                    stage="pre_sync",
                )
                self.optimizer.zero_grad(set_to_none=True)
                self._pending_accumulation = 0
                self._pending_examples = 0
                self._pending_global_examples = 0
                self._pending_ddp_unsynced = False
                self._pending_fsdp_unsynced = False
                self._pending_gradient_example_ids.clear()
                raise FloatingPointError(
                    "non-finite CID gradient detected before Stage A gradient synchronization"
                )
        if self._pending_ddp_unsynced:
            self._sync_pending_stage_a_ddp_gradients()
        if self._pending_fsdp_unsynced:
            raise RuntimeError(
                "cannot step optimizer with unsynchronized FSDP gradients; "
                "force the final accumulation backward to synchronize first"
            )
        if self.preserve_reduced_gradients:
            self._restore_reduced_gradients()
        normalizer = self._gradient_example_normalizer()
        self._set_learning_rate_for_step(self.state.optimizer_steps + 1)
        for _, parameter in self._trainable:
            if parameter.grad is not None:
                parameter.grad.div_(normalizer)

        named_parameters = tuple(
            (name, parameter)
            for name, parameter in self._trainable
            if parameter.grad is not None
        )
        parameters = tuple(parameter for _, parameter in named_parameters)
        recovered_norm_overflow = False
        local_elementwise_finite = True
        offending_parameters: tuple[str, ...] = ()
        stable_gradient_norm: float | None = None
        largest_gradient_maxima: list[tuple[float, str]] | None = None

        if self.gradient_clipper is None:
            gradients = tuple(parameter.grad for parameter in parameters)
            gradient_norm = _gradient_total_norm(gradients)
            local_norm_finite = bool(torch.isfinite(gradient_norm.detach()).all())
            if local_norm_finite:
                _clip_gradients_with_total_norm(
                    parameters,
                    self.config.max_grad_norm,
                    gradient_norm,
                )
            else:
                (
                    local_elementwise_finite,
                    offending_parameters,
                ) = self._gradient_failure_diagnostics(named_parameters)
                if local_elementwise_finite:
                    (
                        stable_gradient_norm,
                        largest_gradient_maxima,
                    ) = self._stable_gradient_l2_norm(named_parameters)
                    if (
                        math.isfinite(stable_gradient_norm)
                        and stable_gradient_norm <= torch.finfo(torch.float32).max
                    ):
                        gradient_norm = torch.tensor(
                            stable_gradient_norm,
                            device=self.tensorizer.text_encoder.device,
                            dtype=torch.float32,
                        )
                        _clip_gradients_with_total_norm(
                            parameters,
                            self.config.max_grad_norm,
                            gradient_norm,
                        )
                        local_norm_finite = True
                        recovered_norm_overflow = True
        else:
            gradient_norm = self.gradient_clipper(self.config.max_grad_norm)
            local_norm_finite = (
                bool(torch.isfinite(gradient_norm.detach()).all())
                if isinstance(gradient_norm, Tensor)
                else math.isfinite(float(gradient_norm))
            )
            if not local_norm_finite:
                (
                    local_elementwise_finite,
                    offending_parameters,
                ) = self._gradient_failure_diagnostics(named_parameters)

        if isinstance(gradient_norm, Tensor):
            reported_gradient_norm = float(gradient_norm.detach().float().cpu())
        else:
            reported_gradient_norm = float(gradient_norm)

        if recovered_norm_overflow:
            self._emit_gradient_diagnostic(
                reported_gradient_norm=reported_gradient_norm,
                elementwise_finite=True,
                offending_parameters=(),
                stable_gradient_norm=stable_gradient_norm,
                largest_gradient_maxima=largest_gradient_maxima,
                recovered=True,
            )

        finite_gradient_norm = local_norm_finite
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            finite_flag = torch.tensor(
                int(finite_gradient_norm),
                device=self.tensorizer.text_encoder.device,
                dtype=torch.int32,
            )
            torch.distributed.all_reduce(finite_flag, op=torch.distributed.ReduceOp.SUM)
            finite_gradient_norm = int(finite_flag.item()) == torch.distributed.get_world_size()
        if not finite_gradient_norm:
            self._emit_gradient_diagnostic(
                reported_gradient_norm=reported_gradient_norm,
                elementwise_finite=local_elementwise_finite,
                offending_parameters=offending_parameters,
                stable_gradient_norm=stable_gradient_norm,
                largest_gradient_maxima=largest_gradient_maxima,
            )
            self.optimizer.zero_grad(set_to_none=True)
            self._pending_accumulation = 0
            self._pending_examples = 0
            self._pending_global_examples = 0
            self._pending_ddp_unsynced = False
            self._pending_fsdp_unsynced = False
            self._pending_gradient_example_ids.clear()
            raise FloatingPointError(
                "non-finite CID gradient norm on at least one rank before optimizer step; "
                f"local_norm={reported_gradient_norm}"
            )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._pending_accumulation = 0
        self._pending_examples = 0
        self._pending_global_examples = 0
        self._pending_ddp_unsynced = False
        self._pending_fsdp_unsynced = False
        self._stage_a_manual_sync_required = False
        self._pending_gradient_example_ids.clear()
        self.state = CIDTrainerState(
            transitions_seen=self.state.transitions_seen,
            optimizer_steps=self.state.optimizer_steps + 1,
            epochs_completed=self.state.epochs_completed,
            rollout_windows_seen_in_epoch=self.state.rollout_windows_seen_in_epoch,
        )

    def _sync_pending_stage_a_ddp_gradients(self) -> None:
        """Average gradients accumulated under DDP ``no_sync`` exactly once."""

        if not self._pending_ddp_unsynced:
            return
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError("unsynchronized Stage A DDP gradients require distributed training")
        world_size = torch.distributed.get_world_size()
        bucket_limit_bytes = 25 * 1024 * 1024
        bucket: list[Tensor] = []
        bucket_bytes = 0
        bucket_key: tuple[torch.device, torch.dtype] | None = None

        def reduce_bucket() -> None:
            nonlocal bucket, bucket_bytes, bucket_key
            if not bucket:
                return
            if len(bucket) == 1:
                torch.distributed.all_reduce(bucket[0], op=torch.distributed.ReduceOp.SUM)
            else:
                torch.distributed.all_reduce_coalesced(
                    bucket,
                    op=torch.distributed.ReduceOp.SUM,
                )
            for gradient in bucket:
                gradient.div_(world_size)
            bucket = []
            bucket_bytes = 0
            bucket_key = None

        for _, parameter in self._trainable:
            # Every rank must issue the exact same collective sequence. Conditional
            # execution can leave a trainable parameter unused on one rank while a
            # peer has a real gradient; a missing local gradient is exactly a zero
            # contribution to the global DDP gradient.
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            gradient = parameter.grad
            gradient_bytes = gradient.numel() * gradient.element_size()
            gradient_key = (gradient.device, gradient.dtype)
            if bucket and (
                gradient_key != bucket_key
                or bucket_bytes + gradient_bytes > bucket_limit_bytes
            ):
                reduce_bucket()
            if gradient_bytes > bucket_limit_bytes:
                torch.distributed.all_reduce(gradient, op=torch.distributed.ReduceOp.SUM)
                gradient.div_(world_size)
                continue
            if not bucket:
                bucket_key = gradient_key
            bucket.append(gradient)
            bucket_bytes += gradient_bytes
        reduce_bucket()
        self._pending_ddp_unsynced = False
        self._stage_a_manual_sync_required = False

    def _gradient_example_normalizer(self) -> float:
        """Return one common per-rank divisor for the global valid-example mean gradient."""

        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        normalizer = float(self._pending_global_examples) / world_size
        if not math.isfinite(normalizer) or normalizer <= 0.0:
            raise RuntimeError("optimizer step requires at least one valid accumulated example")
        return normalizer

    def _make_stage_a_gradient_stash_hook(
        self,
        name: str,
    ) -> Callable[[Tensor], None]:
        """Offload one Stage A leaf gradient as soon as autograd has accumulated it."""

        def stash(parameter: Tensor) -> None:
            if not self._stage_a_backward_cpu_stash_active:
                return
            gradient = parameter.grad
            if gradient is None:
                return
            current = gradient.detach().to(device="cpu", copy=True)
            saved = self._stage_a_cpu_gradient_accumulator.get(name)
            if saved is None:
                self._stage_a_cpu_gradient_accumulator[name] = current
            else:
                saved.add_(current.to(dtype=saved.dtype))
            parameter.grad = None

        return stash

    def _stash_stage_a_gradients_to_cpu(self) -> None:
        """Move accumulated Stage A gradients to reusable host storage."""

        if self._stage_a_async_gradient_accumulator is None:
            for _, parameter in self._trainable:
                gradient = parameter.grad
                if gradient is None or not gradient.is_cuda:
                    continue
                engine = cuda_engine(
                    gradient,
                    capability="AsyncPinnedGradientAccumulator",
                )
                if engine is not None:
                    self._stage_a_async_gradient_accumulator = (
                        engine.AsyncPinnedGradientAccumulator(gradient.device)
                    )
                break
        if self._stage_a_async_gradient_accumulator is not None:
            self._stage_a_async_gradient_accumulator.stash(self._trainable)
            return

        for name, parameter in self._trainable:
            gradient = parameter.grad
            if gradient is None:
                continue
            current = gradient.detach().to(device="cpu", copy=True)
            saved = self._stage_a_cpu_gradient_accumulator.get(name)
            if saved is None:
                self._stage_a_cpu_gradient_accumulator[name] = current
            else:
                saved.add_(current.to(dtype=saved.dtype))
            parameter.grad = None

    def _restore_stage_a_gradients_from_cpu(self) -> None:
        async_accumulator = self._stage_a_async_gradient_accumulator
        if async_accumulator is not None and async_accumulator.has_data:
            async_accumulator.restore(self._trainable)
        if not self._stage_a_cpu_gradient_accumulator:
            return
        parameters = dict(self._trainable)
        for name, saved in self._stage_a_cpu_gradient_accumulator.items():
            parameter = parameters[name]
            restored = saved.to(device=parameter.device, dtype=parameter.dtype)
            if parameter.grad is None:
                parameter.grad = restored
            else:
                parameter.grad.add_(restored)
        self._stage_a_cpu_gradient_accumulator.clear()

    def _stage_a_stash_has_data(self) -> bool:
        async_accumulator = self._stage_a_async_gradient_accumulator
        return bool(self._stage_a_cpu_gradient_accumulator) or bool(
            async_accumulator is not None and async_accumulator.has_data
        )

    def _clear_stage_a_gradient_stash(self) -> None:
        self._stage_a_cpu_gradient_accumulator.clear()
        async_accumulator = self._stage_a_async_gradient_accumulator
        if async_accumulator is not None:
            async_accumulator.clear()

    def _stash_reduced_gradients(self) -> None:
        """Preserve gradients before a backward path that overwrites reduced grads.

        FSDP with parameter CPU offload reduces and offloads each micro-batch gradient,
        but does not accumulate it into an existing CPU gradient outside ``no_sync``.
        Stashing the already-reduced local shards on CPU lets Stage B retain ordinary
        gradient-accumulation semantics without holding full unsharded gradients on GPU.
        """

        for name, parameter in self._trainable:
            gradient = parameter.grad
            if gradient is None:
                continue
            detached = gradient.detach()
            saved = self._reduced_gradient_accumulator.get(name)
            if saved is None:
                self._reduced_gradient_accumulator[name] = detached.clone()
            else:
                saved.add_(detached.to(device=saved.device, dtype=saved.dtype))
            parameter.grad = None

    def _restore_reduced_gradients(self) -> None:
        if not self._reduced_gradient_accumulator:
            return
        parameters = dict(self._trainable)
        for name, saved in self._reduced_gradient_accumulator.items():
            parameter = parameters[name]
            restored = saved.to(device=parameter.device, dtype=parameter.dtype)
            if parameter.grad is None:
                parameter.grad = restored
            else:
                parameter.grad.add_(
                    restored.to(device=parameter.grad.device, dtype=parameter.grad.dtype)
                )
        self._reduced_gradient_accumulator.clear()

    def _combined_gradient_state(self) -> dict[str, Tensor]:
        gradients = {
            name: saved.detach().cpu().clone()
            for name, saved in self._reduced_gradient_accumulator.items()
        }
        async_accumulator = self._stage_a_async_gradient_accumulator
        if async_accumulator is not None and async_accumulator.has_data:
            for name, saved in async_accumulator.snapshot().items():
                if name in gradients:
                    gradients[name].add_(saved.to(dtype=gradients[name].dtype))
                else:
                    gradients[name] = saved
        for name, saved in self._stage_a_cpu_gradient_accumulator.items():
            if name in gradients:
                gradients[name].add_(saved.detach().cpu().to(dtype=gradients[name].dtype))
            else:
                gradients[name] = saved.detach().cpu().clone()
        for name, parameter in self._trainable:
            if parameter.grad is None:
                continue
            current = parameter.grad.detach().cpu()
            if name in gradients:
                gradients[name].add_(current.to(dtype=gradients[name].dtype))
            else:
                gradients[name] = current.clone()
        return gradients

    def _set_learning_rate_for_step(self, step: int) -> None:
        learning_rate = self._learning_rate_for_step(step)
        for group in self.optimizer.param_groups:
            lr_scale = float(group.get("lr_scale", 1.0))
            if not math.isfinite(lr_scale) or lr_scale <= 0.0:
                raise ValueError("optimizer lr_scale must be finite and positive")
            group["lr"] = learning_rate * lr_scale

    def _learning_rate_for_step(self, step: int) -> float:
        if step <= 0:
            raise ValueError("optimizer step must be positive")
        if self.config.warmup_steps and step <= self.config.warmup_steps:
            scale = step / self.config.warmup_steps
        elif self.config.lr_decay_steps:
            floor = self.config.min_learning_rate_ratio
            if self.config.lr_schedule == "wsd-linear":
                if step <= self.config.lr_decay_start_steps:
                    scale = 1.0
                else:
                    decay_span = max(
                        1,
                        self.config.lr_decay_steps - self.config.lr_decay_start_steps,
                    )
                    progress = min(
                        1.0,
                        max(
                            0.0,
                            (step - self.config.lr_decay_start_steps) / decay_span,
                        ),
                    )
                    scale = 1.0 - (1.0 - floor) * progress
            else:
                decay_span = max(1, self.config.lr_decay_steps - self.config.warmup_steps)
                progress = min(
                    1.0,
                    max(0.0, (step - self.config.warmup_steps) / decay_span),
                )
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                scale = floor + (1.0 - floor) * cosine
        else:
            scale = 1.0
        return self.config.learning_rate * scale

    def _sample_timestep(self, *, language_sft: bool = False) -> float:
        if self.config.timestep_min == self.config.timestep_max:
            return self.config.timestep_min
        value = float(torch.rand((), device=self.generator.device, generator=self.generator))
        if (
            language_sft
            and self.adapter.config.backbone_protocol == "cid-ordered"
            and self.config.timestep_max == 1.0
        ):
            # Half the independent language windows start in the same fully
            # unresolved state as runtime; the rest preserve uniform masking.
            if value < 0.5:
                return 1.0
            value = (value - 0.5) * 2.0
        span = self.config.timestep_max - self.config.timestep_min
        return self.config.timestep_min + value * span


def load_cid_adapter_checkpoint(
    adapter: ILLaDACIDAdapter,
    path: str | Path,
    *,
    tokenizer: Any | None = None,
    expected_semantic_pooling: str | None = None,
    require_current_supervision: bool = False,
    allow_ordered_warmstart: bool = False,
) -> CIDTrainerState:
    """Load neural weights, optionally warming a new ordered path from legacy heads."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") not in CIDTrainer.SUPPORTED_CHECKPOINT_VERSIONS:
        raise ValueError("unsupported CID trainer checkpoint version")
    if checkpoint.get("neural_contract_version") != CID_NEURAL_CONTRACT_VERSION:
        raise ValueError("CID trainer checkpoint neural contract is incompatible")
    if (
        require_current_supervision
        and checkpoint.get("supervision_contract_version") != CID_SUPERVISION_CONTRACT_VERSION
    ):
        raise ValueError(
            "Stage B cannot fine-tune a checkpoint trained with incompatible "
            "Need/Display supervision; start from a corrected Stage A checkpoint"
        )
    saved_trainer_config = dict(checkpoint.get("trainer_config", {}))
    saved_pooling = str(saved_trainer_config.get("semantic_pooling", "mean-v1"))
    if expected_semantic_pooling is not None and saved_pooling != expected_semantic_pooling:
        raise ValueError(
            "checkpoint semantic pooling does not match requested training contract: "
            f"{saved_pooling!r} != {expected_semantic_pooling!r}"
        )
    backbone = checkpoint["backbone"]
    if (
        int(backbone["hidden_size"]) != adapter.d_model
        or int(backbone["vocab_size"]) != adapter.vocab_size
        or str(backbone["model_type"]) != str(adapter.backbone.config.model_type)
        or int(backbone.get("mask_token_id", adapter.mask_token_id)) != adapter.mask_token_id
        or not backbone_identity_matches(adapter, backbone.get("identity"))
    ):
        raise ValueError("checkpoint backbone geometry does not match this adapter")
    _validate_tokenizer_identity(checkpoint.get("tokenizer_identity"), tokenizer)
    saved_config = checkpoint["adapter_config"]
    if not _adapter_config_matches(saved_config, adapter.config):
        # This opt-in is for a new training run, never inference or an optimizer
        # resume. Only identical output-head architecture and base identities
        # carry over; the ordered path and optimizer must learn from scratch.
        ordered_config = {
            **saved_config,
            "backbone_protocol": "cid-ordered",
            "thought_tokens": adapter.config.thought_tokens,
            "display_initialization": "preallocated",
            "ordered_preserve_backbone_dtype": adapter.config.ordered_preserve_backbone_dtype,
        }
        if not (
            allow_ordered_warmstart
            and saved_config.get("backbone_protocol", "cid") == "cid"
            and adapter.config.backbone_protocol == "cid-ordered"
            and _adapter_config_matches(ordered_config, adapter.config)
        ):
            raise ValueError("checkpoint CID adapter configuration does not match this adapter")
        source = checkpoint["model_state"]
        heads = {
            name: source[name]
            for name, _ in adapter.named_parameters()
            if name.startswith("output_heads.") and name in source
        }
        expected = {
            name for name, parameter in adapter.named_parameters()
            if name.startswith("output_heads.") and parameter.requires_grad
        }
        if expected != heads.keys():
            raise ValueError("legacy checkpoint does not contain all compatible CID output heads")
        load_cid_adapter_parameter_state(adapter, heads)
        import warnings

        warnings.warn(
            "ordered warm start: loaded legacy CID output heads only; "
            "ordered Thought/evidence path and optimizer retain fresh initialisation",
            RuntimeWarning,
            stacklevel=2,
        )
        return CIDTrainerState()

    missing = load_cid_adapter_open_state(adapter, checkpoint["model_state"])
    if missing:
        # A checkpoint that predates an additive zero-initialised module loads with
        # that module at its identity initialisation. This is intentional and
        # reported so a run cannot silently resume with untrained new capacity.
        import warnings

        warnings.warn(
            "checkpoint predates trainable parameters, keeping their initialisation: "
            + ", ".join(missing),
            RuntimeWarning,
            stacklevel=2,
        )
    state = checkpoint["trainer_state"]
    return CIDTrainerState(
        transitions_seen=int(state["transitions_seen"]),
        optimizer_steps=int(state["optimizer_steps"]),
        epochs_completed=int(state.get("epochs_completed", 0)),
        rollout_windows_seen_in_epoch=int(state.get("rollout_windows_seen_in_epoch", 0)),
    )


def load_cid_adapter_parameter_state(
    adapter: ILLaDACIDAdapter,
    model_state: Mapping[str, Tensor],
) -> None:
    parameters = dict(adapter.named_parameters())
    with torch.no_grad():
        for name, saved in model_state.items():
            parameter = parameters.get(name)
            if parameter is None:
                raise ValueError(f"checkpoint parameter is missing from adapter: {name}")
            if tuple(parameter.shape) != tuple(saved.shape):
                raise ValueError(f"checkpoint parameter shape mismatch: {name}")
            parameter.copy_(saved.to(device=parameter.device, dtype=parameter.dtype))


def load_cid_adapter_open_state(
    adapter: ILLaDACIDAdapter,
    model_state: Mapping[str, Tensor],
) -> tuple[str, ...]:
    """Copy every matching parameter and report trainable ones the checkpoint lacks.

    Used when a checkpoint predates an additive, zero-initialised module: the new
    parameters keep their initialisation, so the pretrained behaviour is preserved
    while training can still learn into them.
    """

    parameters = dict(adapter.named_parameters())
    missing: list[str] = []
    with torch.no_grad():
        for name, parameter in parameters.items():
            saved = model_state.get(name)
            if saved is None:
                if parameter.requires_grad:
                    missing.append(name)
                continue
            if tuple(parameter.shape) != tuple(saved.shape):
                raise ValueError(f"checkpoint parameter shape mismatch: {name}")
            parameter.copy_(saved.to(device=parameter.device, dtype=parameter.dtype))
    return tuple(missing)


def gather_stage_b_parameter_state(
    model: torch.nn.Module,
    adapter: ILLaDACIDAdapter,
) -> dict[str, Tensor] | None:
    import torch.distributed as dist
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel,
        StateDictType,
    )

    if not dist.is_initialized():
        raise RuntimeError("Stage B parameter gathering requires an initialized process group")
    if not isinstance(model, FullyShardedDataParallel):
        raise TypeError("Stage B parameter gathering requires an FSDP model")

    parameter_names = tuple(
        name.replace("._fsdp_wrapped_module.", ".").removeprefix("_fsdp_wrapped_module.")
        for name, _ in adapter.named_parameters()
    )
    if len(parameter_names) != len(set(parameter_names)):
        raise RuntimeError("FSDP parameter names are ambiguous after unwrapping")
    parameter_device = next(adapter.parameters()).device
    with FullyShardedDataParallel.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(
            offload_to_cpu=parameter_device.type != "cpu",
            rank0_only=True,
        ),
    ):
        full_state = model.state_dict()

    if dist.get_rank() != 0:
        return None
    missing = [name for name in parameter_names if name not in full_state]
    if missing:
        raise RuntimeError(
            f"full Stage B state is missing adapter parameters: {missing[:8]}"
        )
    return {name: full_state[name].detach().cpu() for name in parameter_names}


def load_stage_b_semantic_encoder(
    adapter: ILLaDACIDAdapter,
    tokenizer: Any,
    path: str | Path,
    *,
    device: torch.device | str,
    embedding_device: torch.device | str | None = None,
) -> ILLaDATextEncoder:
    """Restore the exact frozen semantic embedding snapshot used by Stage B training."""

    source = Path(path)
    if source.is_dir():
        metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        snapshot_metadata = metadata.get("semantic_embedding_snapshot")
        if not isinstance(snapshot_metadata, Mapping):
            raise ValueError("Stage B checkpoint does not contain a frozen semantic snapshot")
        filename = str(snapshot_metadata.get("file", ""))
        if not filename:
            raise ValueError("Stage B semantic snapshot metadata is missing its file")
        snapshot_path = source / filename
        state = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    else:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        state = checkpoint.get("semantic_embedding_snapshot")
        if not isinstance(state, Mapping):
            raise ValueError("Stage B checkpoint does not contain a frozen semantic snapshot")

    encoder = ILLaDATextEncoder.from_frozen_snapshot_state(
        adapter,
        tokenizer,
        state,
        device=device,
        embedding_device=embedding_device,
    )
    if source.is_dir():
        if encoder.pooling_mode != str(snapshot_metadata.get("pooling_mode", "")):
            raise ValueError("Stage B semantic snapshot pooling metadata is inconsistent")
        if encoder.d_model != int(snapshot_metadata.get("d_model", -1)):
            raise ValueError("Stage B semantic snapshot width metadata is inconsistent")
        weight = state.get("weight")
        if not isinstance(weight, Tensor) or int(weight.shape[0]) != int(
            snapshot_metadata.get("vocab_size", -1)
        ):
            raise ValueError("Stage B semantic snapshot vocabulary metadata is inconsistent")
    return encoder


class ILLaDATrajectoryTensorizer:
    """Turn one supervised trajectory transition into the CID tensor/loss contract."""

    def __init__(
        self,
        adapter: ILLaDACIDAdapter,
        tokenizer: Any,
        scheduler: CIDDiffusionScheduler | None = None,
        *,
        text_encoder: ILLaDATextEncoder | None = None,
        display_replacement_fraction: float = 0.25,
        minimum_thought_slots: int = 8,
        display_canvas_tokens: int | None = None,
        display_canvas_slack_max: int = 1,
        display_canvas_slack_limit: int = 256,
        native_revision_course: NativeRevisionCourse | None = None,
        native_need_route_index: NativeNeedRouteIndex | None = None,
    ) -> None:
        self.adapter = adapter
        self.native_revision_course = native_revision_course
        self.native_need_route_index = native_need_route_index
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder or ILLaDATextEncoder(adapter, tokenizer)
        if self.text_encoder.d_model != adapter.d_model:
            raise ValueError("training text encoder width must match the CID adapter")
        if not 0.0 <= display_replacement_fraction <= 1.0:
            raise ValueError("display_replacement_fraction must be in [0, 1]")
        if minimum_thought_slots <= 0:
            raise ValueError("minimum_thought_slots must be positive")
        self.display_replacement_fraction = display_replacement_fraction
        # Kept as an accepted compatibility knob for older callers. CID v1 always
        # tensorizes the full adapter TCT width, so this no longer changes geometry.
        self.minimum_thought_slots = min(
            minimum_thought_slots,
            adapter.config.max_thought_slots,
        )
        if display_canvas_tokens is None:
            display_canvas_tokens = adapter.config.display_canvas_tokens
        if not 1 < display_canvas_tokens <= adapter.config.max_display_tokens:
            raise ValueError("display_canvas_tokens must be in [2, adapter max_display_tokens]")
        self.display_canvas_tokens = int(display_canvas_tokens)
        if display_canvas_slack_max < 1:
            raise ValueError("display_canvas_slack_max must be positive")
        self.display_canvas_slack_max = int(display_canvas_slack_max)
        if display_canvas_slack_limit < self.display_canvas_tokens:
            raise ValueError("display_canvas_slack_limit must cover the base canvas")
        self.display_canvas_slack_limit = int(display_canvas_slack_limit)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self.eos_token_id = adapter.eos_token_id if eos_token_id is None else int(eos_token_id)
        self.scheduler = scheduler or CIDDiffusionScheduler(
            adapter.mask_token_id, adapter.eos_token_id,
            display_initialization=adapter.config.display_initialization,
            initial_mask_tokens=adapter.config.identity_initial_mask_tokens,
            allow_pending_eos=adapter.config.backbone_protocol == "cid-answer",
        )
        self.materializer = CIDMaterializer()
        self.native_decoder = (
            LFMNativeDisplayDecoder(
                tokenizer,
                mask_id=adapter.mask_token_id,
                eos_id=adapter.eos_token_id,
            ) if adapter.config.backbone_protocol == "lfm-native" else None
        )
        # Offset-major rollout revisits every example in the microbatch. Keep
        # a bounded working set, with strong references to prevent id reuse.
        self._runtime_argument_catalog_cache: OrderedDict[int, tuple[
            TrajectoryExample, ClosedWorldMaterializationCatalog
        ]] = OrderedDict()
        self._teacher_runtime_replay_cache: OrderedDict[int, tuple[
            TrajectoryExample, dict[int, _TeacherRuntimeTransition], dict[str, str]
        ]] = OrderedDict()
        self._trajectory_cache_size = 32

    def _remember_trajectory(self, cache: OrderedDict, example: TrajectoryExample, *values):
        key = id(example)
        cache[key] = (example, *values)
        cache.move_to_end(key)
        while len(cache) > self._trajectory_cache_size:
            cache.popitem(last=False)

    @staticmethod
    def _cached_trajectory(cache: OrderedDict, example: TrajectoryExample):
        key = id(example)
        cached = cache.get(key)
        if cached is not None and cached[0] is example:
            cache.move_to_end(key)
            return cached
        return None

    def tensorize(
        self,
        example: TrajectoryExample,
        source_step: int,
        *,
        timestep: float = 0.5,
        generator: torch.Generator | None = None,
        rollout_state: CIDRolloutState | None = None,
        rollout_denoising_steps: int = 8,
        native_revision_course_sample: bool = False,
        native_revision_course_padding: bool = False,
        native_need_route_sample: bool = False,
        native_need_route_padding: bool = False,
    ) -> CIDTrainingStep:
        if (native_revision_course_sample or native_revision_course_padding) and (
            native_revision_course_sample and native_revision_course_padding
            or self.adapter.config.backbone_protocol != "lfm-native"
            or self.native_revision_course is None or rollout_state is not None
            or not self.adapter.training or not torch.is_grad_enabled()
        ):
            raise ValueError("native revision course is training-only and requires LFM")
        if (native_need_route_sample or native_need_route_padding) and (
            native_need_route_sample and native_need_route_padding
            or native_revision_course_sample or native_revision_course_padding
            or self.adapter.config.backbone_protocol != "lfm-native"
            or self.native_need_route_index is None or rollout_state is not None
            or not self.adapter.training or not torch.is_grad_enabled()
        ):
            raise ValueError("native Need route index is training-only and requires LFM")
        if not 0.0 <= timestep <= 1.0:
            raise ValueError("timestep must be in [0, 1]")
        if rollout_denoising_steps <= 0:
            raise ValueError("rollout_denoising_steps must be positive")
        conditioned_thought = is_conditioned_thought_fixture(example.metadata)
        if conditioned_thought:
            if source_step != 0 or rollout_state is not None:
                raise ValueError(
                    "conditioned Thought fixture requires its supplied teacher state "
                    "at source step 0; bootstrap and autonomous rollout are invalid"
                )
            training_transition_source_steps(
                (target.step for target in example.thought_targets), metadata=example.metadata
            )
            if example.events or example.binding_targets:
                raise ValueError("conditioned Thought fixture cannot carry tool supervision")
            if self._display_text(example, 0) != DISPLAY_UNKNOWN_MARKER:
                raise ValueError(
                    "conditioned Thought fixture requires an unresolved initial Display"
                )
        target_step = source_step + 1
        language_only = bool(example.metadata.get("cid_language_sft", False))
        if language_only and (
            source_step != -1
            or example.thought_targets
            or example.events
            or example.binding_targets
        ):
            raise ValueError("language_sft must have no Thought/TCT or tool trajectory")
        transition = self._teacher_runtime_transition(example, source_step)
        current = transition.current

        device = self.text_encoder.device
        dtype = self.text_encoder.dtype
        capacity = self._trajectory_thought_capacity(example)
        if rollout_state is not None:
            self._validate_rollout_state(rollout_state, capacity)
            rollout_state = self._reclaim_rollout_state(rollout_state, step=target_step)

        current_vectors = self._semantic_vectors(current)
        thought_semantic = torch.zeros(
            (1, capacity, self.adapter.d_model), device=device, dtype=dtype
        )
        role_features = torch.zeros(
            (1, capacity, self.adapter.config.num_roles), device=device, dtype=dtype
        )
        lifecycle_features = torch.zeros(
            (1, capacity, self.adapter.config.num_lifecycles), device=device, dtype=dtype
        )
        uncertainty = torch.ones((1, capacity, 1), device=device, dtype=dtype)
        occupancy = torch.zeros((1, capacity, 1), device=device, dtype=dtype)
        state_noise = torch.ones((1, capacity, 1), device=device, dtype=dtype)
        role_order = tuple(CognitiveRole)
        lifecycle_order = MODELED_LIFECYCLES

        if rollout_state is None:
            if device.type == "cuda" and current:
                slots = torch.tensor([cell.slot for cell in current], device=device)
                thought_semantic[0].index_copy_(
                    0, slots, torch.stack([current_vectors[cell.cell_id] for cell in current])
                )
                # Host construction keeps all scalar writes off the CUDA launch path.
                controls = torch.zeros((capacity, len(role_order) + len(lifecycle_order) + 3),
                                       dtype=dtype)
                controls[:, -2:] = 1.0
                for cell in current:
                    controls[cell.slot, :len(role_order)] = torch.tensor(
                        [cell.roles.get(role, 0.0) for role in role_order], dtype=dtype
                    )
                    lifecycle_index = len(role_order) + lifecycle_order.index(cell.lifecycle)
                    controls[cell.slot, lifecycle_index] = 1.0
                    controls[cell.slot, -3:] = torch.tensor(
                        [1.0, cell.uncertainty, cell.noise], dtype=dtype
                    )
                controls = controls.to(device)
                role_features.copy_(controls[None, :, :len(role_order)])
                lifecycle_features.copy_(controls[None, :, len(role_order):-3])
                occupancy.copy_(controls[None, :, -3:-2])
                uncertainty.copy_(controls[None, :, -2:-1])
                state_noise.copy_(controls[None, :, -1:])
            else:
                for cell in current:
                    thought_semantic[0, cell.slot] = current_vectors[cell.cell_id]
                    occupancy[0, cell.slot, 0] = 1.0
                    uncertainty[0, cell.slot, 0] = cell.uncertainty
                    state_noise[0, cell.slot, 0] = cell.noise
                    lifecycle_features[0, cell.slot, lifecycle_order.index(cell.lifecycle)] = 1.0
                    for role_index, role in enumerate(role_order):
                        role_features[0, cell.slot, role_index] = cell.roles.get(role, 0.0)
            input_runtime_cell_ids = transition.input_runtime_cell_ids
            input_next_cell_serial = transition.input_next_cell_serial
            input_retired_at = transition.input_retired_at
        else:
            thought_semantic.copy_(rollout_state.thought_semantic.to(device=device, dtype=dtype))
            role_features.copy_(rollout_state.role_features.to(device=device, dtype=dtype))
            uncertainty.copy_(rollout_state.uncertainty.to(device=device, dtype=dtype))
            lifecycle_features.copy_(
                rollout_state.lifecycle_features.to(device=device, dtype=dtype)
            )
            occupancy.copy_(rollout_state.slot_occupancy.to(device=device, dtype=dtype))
            state_noise.copy_(rollout_state.local_noise.to(device=device, dtype=dtype))
            if rollout_state.runtime_cell_ids:
                input_runtime_cell_ids = rollout_state.runtime_cell_ids
                input_next_cell_serial = rollout_state.next_cell_serial
            else:
                input_runtime_cell_ids = transition.input_runtime_cell_ids
                input_next_cell_serial = transition.input_next_cell_serial
                input_runtime_cell_ids, input_next_cell_serial = self._fill_missing_runtime_ids(
                    input_runtime_cell_ids,
                    input_next_cell_serial,
                    occupancy,
                )
            input_retired_at = rollout_state.retired_at

        if language_only and self.adapter.config.backbone_protocol == "lfm-native":
            # Language replay must cover the request-only context also used by
            # the joint path. It supplies inputs, not Thought supervision: targets
            # remain Display-only and no factual/tool trajectory is invented.
            digest = hashlib.sha256(example.example_id.encode()).digest()
            request = example.prompt.strip()
            contexts = [(request[:384], CognitiveRole.PLAN)]
            if capacity > 1 and len(request) > 384 and digest[0] % 2:
                contexts.append((request[-384:], CognitiveRole.CONSTRAINT))
            for slot, (context, role) in enumerate(contexts):
                thought_semantic[0, slot] = self.text_encoder.encode_one(
                    context, detach=True,
                ).to(device=device, dtype=dtype)
                occupancy[0, slot, 0] = 1.0
                active = digest[slot + 1] % 2 == 0
                lifecycle = CellLifecycle.ACTIVE if active else CellLifecycle.STABLE
                state_noise[0, slot, 0] = (
                    (digest[slot + 3] % 4) * 0.04 if active else 0.0
                )
                uncertainty[0, slot, 0] = 0.05 + (digest[slot + 5] % 6) * 0.05
                lifecycle_features[0, slot, lifecycle_order.index(lifecycle)] = 1.0
                role_features[0, slot, role_order.index(role)] = 1.0

        if self.scheduler.display_initialization == "preallocated" and rollout_state is None:
            # Quantize teacher corruption to the noise levels actually visited
            # by Runtime's discrete iterative reveal schedule.
            timestep = min(
                rollout_denoising_steps,
                max(1, math.ceil(timestep * rollout_denoising_steps)),
            ) / rollout_denoising_steps
        timestep_tensor = torch.tensor([timestep], device=device)
        # Thought corruption must match the state carried by the runtime. The sampled
        # training timestep remains a Display augmentation only; replacing low-noise
        # TCT state with an unrelated uniform high-noise timestep destroys semantic SNR.
        thought_timesteps = state_noise.to(device=device, dtype=torch.float32).squeeze(-1)
        thought_corruption = self.scheduler.corrupt_thought(
            thought_semantic,
            thought_timesteps,
            occupancy,
            noise_scale=self.text_encoder.semantic_noise_scale,
            generator=generator,
        )
        target_control = self._training_target_control_snapshot(
            occupancy,
            lifecycle_features,
            thought_corruption.noise,
            state_noise,
        )

        (
            percept_projections,
            binding_observation_steps,
            terminal_validated_binding_ids,
        ) = self._available_percept_projections(
            example,
            target_step,
            rollout_state=rollout_state,
        )
        replay_observation_steps = dict(
            () if rollout_state is None else rollout_state.replay_observation_steps
        )
        for binding, event in percept_projections:
            replay_observation_steps[binding.need_id] = max(
                replay_observation_steps.get(binding.need_id, -1),
                int(event.arrival_step),
            )
        supervision_step = self._causal_supervision_step(
            example,
            target_step,
            rollout_state=rollout_state,
            replay_observation_steps=tuple(sorted(replay_observation_steps.items())),
        )
        supervision_transition = (
            transition
            if supervision_step == target_step
            else self._teacher_runtime_transition(example, supervision_step - 1)
        )
        target = supervision_transition.target
        target_by_id = {cell.cell_id: cell for cell in target}
        target_output_slots = dict(supervision_transition.target_output_slots)
        teacher_runtime_ids = dict(supervision_transition.runtime_ids_by_teacher)
        target_vectors = self._semantic_vectors(target)
        if rollout_state is not None:
            # Closed-loop rollout can diverge from the teacher's physical slot layout.
            # Existing occupied slots keep their positional teacher supervision, while
            # teacher cells missing from the causally reachable supervision state must be
            # allocated into the runtime's deterministic first-free prefix.
            target_output_slots = self._runtime_realisable_target_output_slots(
                target_output_slots,
                target_control.occupancy,
            )
        if rollout_state is None or rollout_state.diffusion_step is None:
            diffusion_step = self._runtime_diffusion_step(example, source_step)
            next_diffusion_step = self._runtime_diffusion_step(example, target_step)
            rollout_display_noise_level = (
                None if rollout_state is None else rollout_state.display_noise_level
            )
        else:
            external_progress = self._rollout_projection_has_external_progress(
                rollout_state,
                binding_observation_steps,
                terminal_validated_binding_ids,
            )
            diffusion_step = 0 if external_progress else rollout_state.diffusion_step
            next_diffusion_step = diffusion_step + 1
            rollout_display_noise_level = denoising_noise_level(
                diffusion_step, rollout_denoising_steps
            )

        prompt_ids = self.text_encoder.tokenize_prompt(
            example.prompt, protocol=self.adapter.config.backbone_protocol
        )
        target_display = self._display_text(example, supervision_step)
        target_text_ids = self._encode_display_text(target_display)
        native_full_text = (
            (
                target_display
                if language_only
                else self._native_full_display_reference(example, supervision_step, target_display)
            )
            if self.adapter.config.backbone_protocol == "lfm-native"
            else None
        )
        native_full_ids = (
            self._encode_display_text(native_full_text + "\n[/Answer]")
            if native_full_text is not None else None
        )
        alternative = None
        if native_full_ids is not None and rollout_state is None and source_step >= 0:
            pair_replies = example.metadata.get("native_counterfactual_by_step", {})
            if not isinstance(pair_replies, dict):
                raise ValueError("native_counterfactual_by_step must be a mapping")
            paired_text = pair_replies.get(str(supervision_step))
            if paired_text is not None:
                if (
                    not isinstance(paired_text, str)
                    or not paired_text.strip()
                    or DISPLAY_UNKNOWN_MARKER in paired_text
                    or "[/Answer]" in paired_text
                    or paired_text.strip() == native_full_text.strip()
                ):
                    raise ValueError("invalid native counterfactual reference")
                alternative = self._encode_display_text(paired_text + "\n[/Answer]")
        realized_tokens = target_text_ids.shape[1]
        source_display = None
        source_text_ids = None
        if rollout_state is None and source_step >= 0 and any(
            item.step == source_step for item in example.display_targets
        ):
            source_display = self._display_text(example, source_step)
            if source_display != target_display:
                if self.adapter.config.backbone_protocol == "lfm-native":
                    source_full = self._native_full_display_reference(
                        example, source_step, source_display
                    )
                    source_text_ids = self._encode_display_text(
                        source_full if source_full is not None else source_display
                    )
                else:
                    source_text_ids = self._encode_display_text(source_display)
        required_display_tokens = realized_tokens + 1
        if native_full_ids is not None:
            required_display_tokens = max(
                required_display_tokens, int(native_full_ids.shape[1]) + 1
            )
        if alternative is not None:
            required_display_tokens = max(
                required_display_tokens, int(alternative.shape[1]) + 1
            )
        if source_text_ids is not None:
            required_display_tokens = max(
                required_display_tokens,
                int(source_text_ids.shape[1]) + 1,
            )
        display_canvas_tokens = self._display_canvas_size(
            required_display_tokens,
            rollout_state=rollout_state,
            generator=generator,
        )
        logical_length = (
            (0 if self.adapter.identity_path is not None else self.adapter.config.max_thought_slots)
            + prompt_ids.shape[1] + display_canvas_tokens
        )
        if logical_length > self.adapter.max_position_embeddings:
            raise ValueError(
                "configured TCT prefix, prompt, and display bucket exceed backbone context capacity"
            )

        target_display_ids = torch.full(
            (1, display_canvas_tokens),
            self.adapter.mask_token_id,
            device=device,
            dtype=torch.long,
        )
        target_display_ids[:, :realized_tokens] = target_text_ids
        target_display_ids[:, realized_tokens] = self.eos_token_id
        display_supervision_mask = torch.zeros_like(target_display_ids, dtype=torch.bool)
        display_supervision_mask[:, : realized_tokens + 1] = True

        if rollout_state is None and source_step == -1 and not language_only:
            # The virtual bootstrap transition must match inference exactly: an empty
            # TCT plus one unresolved Display token followed by EOS, with the rest of
            # the physical canvas kept as latent capacity.  Corrupting the teacher's
            # step-0 answer draft here leaks a much easier initialization distribution
            # than the runtime ever receives.
            display_input_ids = torch.full_like(
                target_display_ids,
                self.adapter.mask_token_id,
            )
            display_input_ids[
                :, self.adapter.config.initial_display_mask_tokens(display_canvas_tokens)
            ] = self.eos_token_id
            display_labels = target_display_ids.clone()
            display_labels[~display_supervision_mask] = -100
            display_labels[display_input_ids == target_display_ids] = -100
            display_noise = torch.ones(
                (*display_input_ids.shape, 1),
                device=device,
                dtype=dtype,
            )
        elif rollout_state is None and source_text_ids is not None:
            source_display_ids = torch.full_like(
                target_display_ids,
                self.adapter.mask_token_id,
            )
            source_tokens = int(source_text_ids.shape[1])
            source_display_ids[:, :source_tokens] = source_text_ids
            source_display_ids[:, source_tokens] = self.eos_token_id
            transition_mask = display_supervision_mask & (
                source_display_ids != target_display_ids
            )
            if self.scheduler.display_initialization == "preallocated":
                # A prior teacher Display draft is already a genuine editable
                # state. Real Runtime does not independently randomize stable
                # text on every iteration; supervise the actual required edits.
                display_input_ids = source_display_ids
                display_labels = torch.full_like(target_display_ids, -100)
                display_labels[transition_mask] = target_display_ids[transition_mask]
                display_noise = torch.full(
                    (*display_input_ids.shape, 1),
                    timestep,
                    device=device, dtype=dtype,
                )
            else:
                stable_mask = display_supervision_mask & ~transition_mask
                display_corruption = self.scheduler.corrupt_display(
                    source_display_ids,
                    timestep_tensor,
                    eligible_mask=stable_mask,
                    vocab_size=self.adapter.vocab_size,
                    replacement_fraction=self.display_replacement_fraction,
                    generator=generator,
                    _timesteps_validated=True,
                )
                display_input_ids = display_corruption.token_ids
                display_labels = display_corruption.labels
                display_labels[transition_mask] = target_display_ids[transition_mask]
                display_noise = display_corruption.noise * display_supervision_mask.unsqueeze(-1)
                display_noise = torch.where(
                    transition_mask.unsqueeze(-1),
                    torch.ones_like(display_noise),
                    display_noise,
                )
        elif rollout_state is None:
            if self.scheduler.display_initialization == "preallocated":
                display_corruption = self.scheduler.corrupt_preallocated_display(
                    target_display_ids, timestep_tensor, generator=generator,
                )
                display_noise = display_corruption.noise
            else:
                display_corruption = self.scheduler.corrupt_display(
                    target_display_ids,
                    timestep_tensor,
                    eligible_mask=display_supervision_mask,
                    vocab_size=self.adapter.vocab_size,
                    replacement_fraction=self.display_replacement_fraction,
                    generator=generator,
                    _timesteps_validated=True,
                )
                display_noise = (
                    display_corruption.noise * display_supervision_mask.unsqueeze(-1)
                )
            display_input_ids = display_corruption.token_ids
            display_labels = display_corruption.labels
        else:
            display_input_ids = torch.full_like(target_display_ids, self.adapter.mask_token_id)
            previous_display = rollout_state.display_ids.to(device=device, dtype=torch.long)
            if previous_display.shape[1] > display_input_ids.shape[1]:
                raise ValueError("rollout display exceeds configured training display capacity")
            display_input_ids[:, : previous_display.shape[1]] = previous_display
            display_labels = target_display_ids.clone()
            display_labels[~display_supervision_mask] = -100
            display_labels[display_input_ids == target_display_ids] = -100
            display_noise = torch.full(
                (*display_input_ids.shape, 1),
                float(rollout_display_noise_level),
                device=device,
                dtype=dtype,
            )

        if (
            self.scheduler.display_initialization == "preallocated"
            and target_display == DISPLAY_UNKNOWN_MARKER
            and rollout_state is None
        ):
            # An unknown answer is not an empty answer. Keep its tentative
            # EOS at the end until real content arrives. In particular, do
            # not reveal the transport-only EOS at position zero.
            display_input_ids.fill_(self.adapter.mask_token_id)
            display_input_ids[:, -1] = self.eos_token_id

        if self.scheduler.display_initialization == "preallocated":
            # Runtime passes the same scalar denoising level to every position
            # including latent tail positions. Teacher and rollout paths must
            # preserve this condition instead of zeroing the unsupervised tail.
            noise_level = (
                float(rollout_display_noise_level)
                if rollout_state is not None
                else 1.0 if source_step == -1 and not (
                    language_only and self.adapter.config.backbone_protocol == "cid-ordered"
                ) else timestep
            )
            display_noise = torch.full_like(display_noise, noise_level)

        # The dataset's <|cid_unknown|> means an unresolved Display position,
        # and is encoded using the same [MASK] ID as diffusion corruption.
        # [MASK] is an *input placeholder*, not a valid completed output token:
        # supervising it as a correct CE class teaches the model to keep the
        # canvas unresolved (and produces empty text after decoding). This can
        # occur on ordinary teacher-forced unchanged-unknown transitions as
        # well as partially-known answer drafts.
        display_labels[display_labels == self.adapter.mask_token_id] = -100
        if self.adapter.config.backbone_protocol == "lfm-native":
            # The original LFM generates a lexical [/Answer] delimiter, not
            # the CID transport EOS. Keep EOS exclusively as a hidden state
            # sentinel, never a student language-class target.
            display_labels[display_labels == self.eos_token_id] = -100
            display_input_ids[
                :, :-1
            ] = torch.where(
                display_input_ids[:, :-1] == self.eos_token_id,
                self.adapter.mask_token_id,
                display_input_ids[:, :-1],
            )
            display_input_ids[:, -1] = self.eos_token_id
        display_answer_ids = None
        display_answer_position_mask = None
        if self.adapter.config.backbone_protocol == "lfm-native":
            # Native inference and bootstraps start from a free MASK canvas.
            # Only verified complete references may supply partially visible
            # text for denoising augmentation; genuine prior drafts stay editable.
            if rollout_state is None:
                display_input_ids.fill_(self.adapter.mask_token_id)
                if source_text_ids is not None:
                    # A genuinely different prior draft is a valid editing
                    # input. Repeated identical teacher drafts would leak the
                    # correct target and reward mere copying.
                    source_count = int(source_text_ids.shape[1])
                    display_input_ids[:, :source_count] = source_text_ids
                    display_input_ids[:, :source_count][
                        display_input_ids[:, :source_count] == self.eos_token_id
                    ] = self.adapter.mask_token_id
                display_input_ids[:, -1] = self.eos_token_id
            # Runtime conditions the whole native canvas at one denoising
            # level, including the latent tail beyond the short answer.
            native_noise = (
                float(rollout_display_noise_level)
                if rollout_state is not None and rollout_display_noise_level is not None
                else 1.0 if source_step == -1 else timestep
            )
            display_noise.fill_(native_noise)
            display_labels.fill_(-100)
            if native_full_ids is not None:
                full_length = int(native_full_ids.shape[1])
                # Preserve actual prior drafts and closed-loop predictions.
                # For ordinary teacher states sample genuine masked references.
                prior_visible = source_text_ids is not None and bool(
                    source_text_ids.ne(self.adapter.mask_token_id).any()
                )
                if (
                    rollout_state is None
                    and (language_only or source_step >= 0)
                    and not prior_visible
                ):
                    display_input_ids, display_labels, native_noise = corrupt_native_reference(
                        native_full_ids, display_input_ids,
                        mask_id=self.adapter.mask_token_id, eos_id=self.eos_token_id,
                        # Old fixtures lack reciprocal references. Never reveal an
                        # answer token from them: use an entirely masked canvas.
                        timestep=1.0 if conditioned_thought and alternative is None else timestep,
                        generator=generator, alternative=alternative,
                        denoising_steps=rollout_denoising_steps,
                    )
                    display_noise.fill_(native_noise)
                else:
                    display_labels[:, :full_length] = native_full_ids
                    display_labels[display_input_ids.eq(display_labels)] = -100
            if native_revision_course_sample:
                if (native_full_ids is None or self.native_revision_course is None
                        or rollout_state is not None or not self.adapter.training
                        or not torch.is_grad_enabled()):
                    raise ValueError("invalid native revision course training context")
                course_view = self.native_revision_course.render(
                    example, source_step, supervision_step,
                    native_full_ids, display_input_ids,
                    mask_id=self.adapter.mask_token_id, eos_id=self.eos_token_id,
                    vocab_size=self.adapter.vocab_size,
                )
                if course_view is None:
                    raise ValueError("native revision course exposure has no supervised target")
                display_input_ids, display_labels, course_mode = course_view
                if course_mode == "full":
                    # Explicit reset to runtime fully unresolved Display.
                    display_noise.fill_(1.0)
                    diffusion_step, next_diffusion_step = 0, 1
            # Partial unknown drafts do not establish a full answer target.
            # Their tool/thought supervision remains active until the
            # evidence needed for a complete Display is available.
            display_answer_ids = target_text_ids.clone()
            if bool(display_answer_ids.eq(self.adapter.mask_token_id).any()):
                display_answer_ids.fill_(-100)
            elif native_full_ids is not None:
                # Full replies already supervise their facts and termination.
                # Avoid duplicate unconstrained factual span supervision.
                display_answer_ids.fill_(-100)
            display_answer_position_mask = torch.ones_like(
                display_input_ids, dtype=torch.bool
            )
            display_answer_position_mask[:, -1] = False

        if (
            self.adapter.config.backbone_protocol == "cid-ordered"
            and DISPLAY_UNKNOWN_MARKER in target_display
        ):
            # Partial drafts are not a stop target. Teach EOS only from a
            # known complete reply, not a transport boundary before evidence.
            display_labels[display_labels == self.eos_token_id] = -100

        if target_display == DISPLAY_UNKNOWN_MARKER:
            # The trailing EOS in the transport encoding of a wholly unknown
            # answer is only a physical canvas sentinel. It does not certify
            # that a finished answer exists. Rewarding it teaches the model
            # to close the Display immediately after an unresolved [MASK].
            # Readiness/waiting must be supervised by cognitive/need state,
            # not by positive output-token or EOS labels here.
            display_labels.fill_(-100)

        rollout_routes = (
            {}
            if rollout_state is None
            else {route.need_id: route for route in rollout_state.binding_routes}
        )
        runtime_ids_by_teacher = {
            cell_id: runtime_id
            for cell_id, slot in target_output_slots.items()
            if slot < len(input_runtime_cell_ids)
            and (runtime_id := input_runtime_cell_ids[slot]) is not None
        }
        percept_routes = tuple(
            self._percept_route(
                binding,
                rollout_routes=rollout_routes,
                closed_loop=rollout_state is not None,
                runtime_ids_by_teacher=(
                    runtime_ids_by_teacher if rollout_state is not None else teacher_runtime_ids
                ),
            )
            for binding, _ in percept_projections
        )
        promoted_fact_texts = self._promoted_fact_texts(
            example,
            target_step,
            carried=() if rollout_state is None else rollout_state.promoted_fact_texts,
            allowed_binding_ids=(
                None if rollout_state is None else frozenset(rollout_state.executable_binding_ids)
            ),
            percept_projections=(None if rollout_state is None else percept_projections),
            percept_routes=(None if rollout_state is None else percept_routes),
        )
        fact_memory = self.text_encoder.encode_texts(
            (
                *(
                    canonical_fact_text(key=str(key), value=value, source_type="dataset")
                    for key, value in example.protected_facts.items()
                ),
                *promoted_fact_texts,
            ),
            detach=True,
        )
        percept_texts = tuple(
            canonical_percept_text(
                source=event.source, value=event.value, version=event.version,
                target_cells=route.target_cells, target_display=route.target_display,
            )
            for (_, event), route in zip(percept_projections, percept_routes, strict=True)
        )
        percept_memory = self.text_encoder.encode_texts(percept_texts, detach=True)
        percept_cell_slots = (
            {
                runtime_id: slot
                for cell_id, slot in target_output_slots.items()
                if (runtime_id := teacher_runtime_ids.get(cell_id)) is not None
            }
            if rollout_state is None
            else {
                runtime_id: slot
                for slot, runtime_id in enumerate(input_runtime_cell_ids)
                if runtime_id is not None
            }
        )
        percept_thought_mask, percept_display_mask = self._percept_target_masks(
            percept_routes,
            cell_slots=percept_cell_slots,
            display_length=display_input_ids.shape[1],
            thought_slots=capacity,
            device=device,
        )
        source_memory = self.text_encoder.encode_source_descriptors(
            example.source_descriptors,
            detach=True,
        )

        # Post-EOS positions remain latent display capacity rather than padding. Runtime may move
        # EOS on a later diffusion step, so training must expose the same positions and position
        # IDs.
        display_padding_mask = torch.zeros_like(display_input_ids, dtype=torch.bool)

        batch = CIDTensorBatch(
            thought_semantic=thought_corruption.semantic,
            role_features=role_features,
            uncertainty=uncertainty,
            local_noise=thought_corruption.noise,
            slot_occupancy=occupancy,
            prompt_ids=prompt_ids,
            display_ids=display_input_ids,
            display_noise=display_noise,
            fact_memory=fact_memory,
            percept_memory=percept_memory,
            source_memory=source_memory,
            lifecycle_features=lifecycle_features,
            percept_thought_mask=percept_thought_mask,
            percept_display_mask=percept_display_mask,
            display_padding_mask=display_padding_mask,
        )
        observed_binding_ids = frozenset(binding.need_id for binding, _ in percept_projections)
        targets = self._targets(
            example=example,
            source_step=source_step,
            target_step=supervision_step,
            target_by_id=target_by_id,
            target_output_slots=target_output_slots,
            target_vectors=target_vectors,
            display_labels=display_labels,
            display_answer_ids=display_answer_ids,
            display_answer_position_mask=display_answer_position_mask,
            display_supervision_mask=display_supervision_mask,
            input_occupancy=occupancy,
            input_control=target_control,
            observed_binding_ids=(observed_binding_ids if rollout_state is not None else None),
            active_binding_ids=(
                None if rollout_state is None else frozenset(rollout_state.active_binding_ids)
            ),
            binding_routes=(
                None
                if rollout_state is None
                else {route.need_id: route for route in rollout_state.binding_routes}
            ),
            input_runtime_cell_ids=input_runtime_cell_ids,
            thought_slots=capacity,
            dtype=dtype,
            device=device,
        )
        width = self.adapter.config.thought_tokens
        if width:
            mask = self.adapter.mask_token_id
            batch.percept_ids = self.text_encoder.ordered_percepts(
                tuple(f"{e.source}: {stable_text(e.value)}" for _, e in percept_projections),
                width,
            )

            def encode_cells(cells, fill):
                storage = torch.full((1, capacity, width), fill, dtype=torch.long)
                for slot, cell in cells:
                    ids = self.text_encoder.thought_tokens(
                        cell.semantic_text, width, self.adapter.eos_token_id
                    )
                    storage[0, slot, :len(ids)] = torch.tensor(ids)
                return storage.to(device)

            if rollout_state is None:
                # Present only the preceding step, occasionally starting a
                # whole cell blank as happens immediately after allocation.
                ids = encode_cells(((cell.slot, cell) for cell in current), mask)
                draw = torch.rand((1, capacity, 1), generator=generator, device=device)
                corrupt = torch.rand(ids.shape, generator=generator, device=device)
                batch.thought_ids = ids if conditioned_thought else ids.masked_fill(
                    (draw < 0.25) | (corrupt < state_noise), mask
                )
            else:
                if rollout_state.thought_ids is None:
                    raise ValueError("ordered Thought rollout requires the prior token state")
                batch.thought_ids = rollout_state.thought_ids
            targets.thought_labels = encode_cells(
                ((target_output_slots[key], cell) for key, cell in target_by_id.items()), -100
            )
            eos = batch.thought_ids.eq(self.adapter.eos_token_id)
            targets.thought_labels.masked_fill_(eos.cumsum(-1) - eos.long() > 0, -100)
        if (
            self.adapter.config.backbone_protocol == "cid-ordered"
            and rollout_state is None and source_step >= 0
            and source_display == target_display
            and supervision_step == target_step
            and example.metadata.get("task_kind") == "evidence_counterfactual"
            and DISPLAY_UNKNOWN_MARKER not in target_display
        ):
            # Preserve real drafts and rollout states. For a subset of verified
            # stable teacher pairs whose value is still present in the actual
            # unmasked cognitive input, build identical visible Display contexts.
            contrast = self._ordered_steady_counterfactual(
                example, source_step, supervision_step, target_display,
                batch, current, target_display_ids, timestep_tensor,
                generator=generator, denoising_steps=rollout_denoising_steps,
            )
            if contrast is not None:
                batch.display_ids = contrast.token_ids
                batch.display_noise = contrast.noise.to(dtype=dtype)
                targets.display_ids = contrast.labels
        if native_need_route_sample:
            self.native_need_route_index.apply(
                example, source_step, supervision_step, target_display, targets,
                observed_binding_ids=observed_binding_ids,
                binding_observation_steps=binding_observation_steps,
            )
        elif native_need_route_padding:
            self.native_need_route_index.mask_display(targets)
        if language_only or native_revision_course_sample or native_revision_course_padding:
            targets.display_only_mask = torch.ones(1, device=device, dtype=torch.bool)
            targets.display_answer_ids = None
            targets.display_answer_position_mask = None
        return CIDTrainingStep(
            example_id=example.example_id,
            source_step=source_step,
            target_step=target_step,
            supervision_step=supervision_step,
            diffusion_step=diffusion_step,
            next_diffusion_step=next_diffusion_step,
            batch=batch,
            targets=targets,
            promoted_fact_texts=promoted_fact_texts,
            observed_binding_ids=tuple(observed_binding_ids),
            binding_observation_steps=binding_observation_steps,
            replay_observation_steps=tuple(sorted(replay_observation_steps.items())),
            terminal_validated_binding_ids=terminal_validated_binding_ids,
            input_binding_routes=(() if rollout_state is None else rollout_state.binding_routes),
            input_runtime_cell_ids=input_runtime_cell_ids,
            input_next_cell_serial=input_next_cell_serial,
            input_retired_at=input_retired_at,
            display_revision_controller=(
                None if rollout_state is None else rollout_state.display_revision_controller
            ),
        )

    def _ordered_steady_counterfactual(
        self,
        example: TrajectoryExample,
        source_step: int,
        supervision_step: int,
        target_display: str,
        batch: CIDTensorBatch,
        current: tuple[ThoughtTarget, ...],
        target_ids: Tensor,
        timestep: Tensor,
        *,
        generator: torch.Generator | None,
        denoising_steps: int,
    ) -> DisplayCorruption | None:
        """Conservative verified-integer fixture augmentation, not a new target.

        A complete pair annotation alone is insufficient: the known value must
        be in the actual ordered percept route or surviving eligible Thought
        tokens. Do not hide the only remaining memory of an observed result.
        """
        metadata = example.metadata
        if metadata.get("native_full_display_verified") is not True:
            return None
        reviewer = metadata.get("native_full_display_reviewer")
        own = metadata.get("native_full_display_by_step", {})
        pairs = metadata.get("native_counterfactual_by_step", {})
        if not isinstance(reviewer, str) or not reviewer.strip():
            return None
        if not isinstance(own, dict) or not isinstance(pairs, dict):
            return None
        alternative = pairs.get(str(supervision_step))
        if (
            own.get(str(supervision_step)) != target_display
            or not isinstance(alternative, str) or not alternative.strip()
            or alternative == target_display or DISPLAY_UNKNOWN_MARKER in alternative
            or "[/Answer]" in alternative
        ):
            return None
        if len(example.events) != 1:
            return None
        event = example.events[0]
        if event.arrival_step > source_step or not isinstance(event.value, Mapping):
            return None
        literal = event.value.get("value")
        if type(literal) is not int:
            return None
        pattern = re.compile(r"(?<!\w)" + re.escape(str(literal)) + r"(?!\w)")
        own_matches = list(pattern.finditer(target_display))
        if len(own_matches) != 1:
            return None
        match = own_matches[0]
        prefix, suffix = target_display[:match.start()], target_display[match.end():]
        if not alternative.startswith(prefix) or not alternative.endswith(suffix):
            return None
        end = len(alternative) - len(suffix)
        other_literal = alternative[len(prefix):end]
        if not re.fullmatch(r"-?\d+", other_literal) or int(other_literal) == literal:
            return None
        own_literal_ids = self._encode_display_text(str(literal)).flatten()
        other_literal_ids = self._encode_display_text(other_literal).flatten()
        # Equal tokenized literal widths preserve matched Thought corruption
        # geometry; differing reply lengths are still handled by the scheduler.
        if (
            not own_literal_ids.numel() or own_literal_ids.numel() != other_literal_ids.numel()
            or torch.equal(own_literal_ids, other_literal_ids)
        ):
            return None
        for ids in (own_literal_ids, other_literal_ids):
            if bool((ids.eq(self.adapter.mask_token_id) | ids.eq(self.adapter.eos_token_id)).any()):
                return None
        def contains(rows: Tensor) -> bool:
            size = int(own_literal_ids.numel())
            return bool(
                rows.numel() and rows.shape[-1] >= size
                and rows.unfold(-1, size, 1).eq(own_literal_ids).all(-1).any()
            )
        reachable = False
        if batch.percept_ids is not None and batch.percept_display_mask is not None:
            addressed = batch.percept_display_mask[0].any(0)
            reachable = contains(batch.percept_ids[0, addressed])
        if not reachable and batch.thought_ids is not None:
            slots = [
                cell.slot for cell in current
                if cell.lifecycle is not CellLifecycle.RETIRED
                and pattern.search(cell.semantic_text)
                and (cell.roles.get(CognitiveRole.PERCEPT, 0.0) > 0
                     or cell.roles.get(CognitiveRole.CONCLUSION, 0.0) > 0)
            ]
            if slots:
                live = live_slot_occupancy(batch.slot_occupancy, batch.lifecycle_features)
                thought_rows = batch.thought_ids[0, slots][live[0, slots, 0] > 0]
                # Ordered forward excludes retired slots and tokens after the
                # first EOS. Physically retained values in either are not
                # readable by Display, even if their IDs still exist.
                visible = thought_rows.eq(self.adapter.eos_token_id).cumsum(-1).eq(0)
                reachable = contains(thought_rows.masked_fill(~visible, self.adapter.mask_token_id))
        if not reachable:
            return None
        alternative_ids = self._encode_display_text(alternative)
        width = int(alternative_ids.shape[1])
        target_eos = target_ids.eq(self.adapter.eos_token_id)
        if int(target_eos.sum()) != 1 or not width:
            return None
        target_width = int(target_eos.long().argmax(1).item())
        if (
            not target_width
            or bool(target_ids[:, :target_width].eq(self.adapter.mask_token_id).any())
            or bool(alternative_ids.eq(self.adapter.mask_token_id).any())
            or bool(alternative_ids.eq(self.adapter.eos_token_id).any())
        ):
            return None
        # Both complete targets need identical bucket geometry and a spare EOS
        # position. No enlarged canvas or padding leak on one side only.
        granularity = max(1, self.display_canvas_tokens)
        if (
            (width + granularity) // granularity != (target_width + granularity) // granularity
            or max(width, target_width) + 2 > target_ids.shape[1]
        ):
            return None
        counterfactual_ids = torch.full_like(target_ids, self.adapter.mask_token_id)
        counterfactual_ids[:, :width] = alternative_ids
        counterfactual_ids[:, width] = self.adapter.eos_token_id
        if torch.equal(target_ids, counterfactual_ids):
            return None
        if float(torch.rand((), device=target_ids.device, generator=generator)) >= 0.5:
            return None  # retain genuine normal steady-state examples
        return self.scheduler.corrupt_preallocated_counterfactual(
            target_ids, counterfactual_ids, timestep,
            denoising_steps=denoising_steps, generator=generator,
        )

    @staticmethod
    def _rollout_projection_has_external_progress(
        state: CIDRolloutState,
        observation_steps: tuple[tuple[str, int], ...],
        validated_binding_ids: tuple[str, ...],
    ) -> bool:
        previous = dict(state.binding_observation_steps)
        if any(previous.get(need_id) != step for need_id, step in observation_steps):
            return True
        return bool(set(validated_binding_ids) - set(state.terminal_validated_binding_ids))

    @staticmethod
    def _matching_binding_events(
        example: TrajectoryExample, binding: Any, target_step: int
    ) -> tuple[Any, ...]:
        return tuple(
            event
            for event in example.events
            if event.arrival_step <= target_step
            and event.source == binding.source
            and dict(event.arguments) == dict(binding.arguments)
        )

    @staticmethod
    def _matching_rollout_events(
        example: TrajectoryExample,
        binding: Any,
        route: CIDRolloutBindingRoute,
        target_step: int,
    ) -> tuple[Any, ...]:
        """Match the exact work item that the model launched in closed loop."""

        if route.work_key:
            # Runtime-decoded routes always carry their exact work key, including
            # intentionally empty argument sets for partial-argument sources.
            work_key = route.work_key
        else:
            # Legacy/manual rollout routes may predate explicit work-key state.
            source = route.source or binding.source
            arguments = dict(route.arguments) if route.arguments else dict(binding.arguments)
            work_key = canonical_work_key(source, arguments)
        return tuple(
            event
            for event in example.events
            if event.arrival_step <= target_step
            and canonical_work_key(event.source, event.arguments) == work_key
        )

    def _available_percept_projections(
        self,
        example: TrajectoryExample,
        target_step: int,
        *,
        rollout_state: CIDRolloutState | None,
    ) -> tuple[tuple[tuple[Any, Any], ...], tuple[tuple[str, int], ...], tuple[str, ...]]:
        projections: list[tuple[Any, Any]] = []
        if rollout_state is None:
            observation_steps: dict[str, int] = {}
            for binding in example.binding_targets:
                if binding.first_need_step > target_step:
                    continue
                matching = self._matching_binding_events(example, binding, target_step)
                if not matching:
                    continue
                latest = max(matching, key=lambda event: event.arrival_step)
                observation_steps[binding.need_id] = latest.arrival_step
                if binding.freshness is FreshnessDemand.ONCE and latest.arrival_step < target_step:
                    continue
                projections.append((binding, latest))
            return (
                tuple(projections),
                tuple(sorted(observation_steps.items())),
                (),
            )

        bindings = {binding.need_id: binding for binding in example.binding_targets}
        observation_steps = dict(rollout_state.binding_observation_steps)
        validated = set(rollout_state.terminal_validated_binding_ids)
        for route in rollout_state.binding_routes:
            if not route.runtime_active:
                continue
            replay_id = route.replay_binding_id or route.need_id
            binding = bindings.get(replay_id)
            if binding is None or binding.first_need_step > target_step:
                continue
            matching = self._matching_rollout_events(example, binding, route, target_step)
            if not matching:
                continue
            previous_step = observation_steps.get(route.need_id)
            if previous_step is not None and route.freshness in (
                FreshnessDemand.ONCE,
                FreshnessDemand.MAX_AGE,
            ):
                held = tuple(event for event in matching if event.arrival_step <= previous_step)
                if not held:
                    continue
                selected = max(held, key=lambda event: event.arrival_step)
            else:
                selected = max(matching, key=lambda event: event.arrival_step)

            if previous_step != selected.arrival_step:
                observation_steps[route.need_id] = selected.arrival_step
                validated.discard(route.need_id)
            projections.append((binding, selected))

            # A converged ALWAYS binding performs one terminal refresh before the
            # runtime is allowed to finalize. Dataset events are discrete snapshots,
            # so replaying the selected event here represents completion of that read
            # even when the source returns the same version/value.
            if (
                rollout_state.quiescent
                and rollout_state.converged
                and route.freshness is FreshnessDemand.ALWAYS
            ):
                validated.add(route.need_id)

        return (
            tuple(projections),
            tuple(sorted(observation_steps.items())),
            tuple(sorted(validated)),
        )

    def _causal_supervision_step(
        self,
        example: TrajectoryExample,
        target_step: int,
        *,
        rollout_state: CIDRolloutState | None,
        replay_observation_steps: tuple[tuple[str, int], ...],
    ) -> int:
        """Clamp closed-loop supervision to evidence the rollout actually obtained.

        Teacher trajectories advance when replay observations arrive.  A model rollout may
        fail to materialize the corresponding need/source/arguments, so that observation is
        not causally available to the model.  Supervising the later teacher state anyway
        teaches the model to hallucinate tool-derived facts.  Hold supervision at the latest
        teacher step before the first missing observation until the runtime route really
        obtains it.
        """

        if rollout_state is None:
            return target_step

        observed_by_replay = dict(replay_observation_steps)

        supervision_step = target_step
        for binding in example.binding_targets:
            matching = self._matching_binding_events(example, binding, target_step)
            if not matching:
                continue
            observed_step = observed_by_replay.get(binding.need_id, -1)
            missing_steps = tuple(
                event.arrival_step for event in matching if event.arrival_step > observed_step
            )
            if missing_steps:
                supervision_step = min(supervision_step, min(missing_steps) - 1)

        # Neural-contract-v4 datasets currently place external observations after step 0.
        # Keep the guard explicit so malformed/legacy data cannot request a nonexistent
        # teacher target at step -1.
        return max(0, supervision_step)

    def rollout_external_progress(
        self,
        example: TrajectoryExample,
        target_step: int,
        state: CIDRolloutState,
    ) -> bool:
        """Whether a quiescent closed-loop row may execute another model step."""

        if state.terminal:
            return False
        if not state.quiescent:
            return True
        observations = dict(state.binding_observation_steps)
        validated = frozenset(state.terminal_validated_binding_ids)
        bindings = {binding.need_id: binding for binding in example.binding_targets}
        for route in state.binding_routes:
            if not route.runtime_active:
                continue
            binding = bindings.get(route.replay_binding_id or route.need_id)
            if binding is None:
                continue
            matching = self._matching_rollout_events(example, binding, route, target_step)
            if not matching:
                continue
            if route.need_id not in observations:
                return True
            if (
                state.converged
                and route.freshness is FreshnessDemand.ALWAYS
                and route.need_id not in validated
            ):
                return True
        return False

    def _promoted_fact_texts(
        self,
        example: TrajectoryExample,
        target_step: int,
        *,
        carried: tuple[str, ...],
        allowed_binding_ids: frozenset[str] | None,
        percept_projections: tuple[tuple[Any, Any], ...] | None = None,
        percept_routes: tuple[CIDRolloutBindingRoute, ...] | None = None,
    ) -> tuple[str, ...]:
        texts = list(carried)
        descriptors = {str(item.get("name", "")): item for item in example.source_descriptors}
        if percept_projections is not None:
            if percept_routes is None or len(percept_routes) != len(percept_projections):
                raise ValueError("closed-loop promoted facts require matching runtime routes")
            for (binding, event), route in zip(percept_projections, percept_routes, strict=True):
                descriptor = descriptors.get(binding.source)
                if descriptor is None or not bool(descriptor.get("promote_results_to_fact", False)):
                    continue
                prefix = f"fact=binding:{route.need_id} |"
                texts = [text for text in texts if not text.startswith(prefix)]
                texts.append(
                    canonical_fact_text(
                        key=f"binding:{route.need_id}",
                        value=event.value,
                        source_type=binding.source,
                        version=event.version,
                    )
                )
            return tuple(texts)

        seen = set(texts)
        for binding in example.binding_targets:
            if allowed_binding_ids is not None and binding.need_id not in allowed_binding_ids:
                continue
            descriptor = descriptors.get(binding.source)
            if descriptor is None or not bool(descriptor.get("promote_results_to_fact", False)):
                continue
            matching = tuple(
                event
                for event in example.events
                if event.arrival_step <= target_step
                and event.source == binding.source
                and dict(event.arguments) == dict(binding.arguments)
            )
            if not matching:
                continue
            event = max(matching, key=lambda item: item.arrival_step)
            runtime_need_id = self._runtime_need_id_for_binding(example, binding)
            text = canonical_fact_text(
                key=f"binding:{runtime_need_id}",
                value=event.value,
                source_type=binding.source,
                version=event.version,
            )
            if text not in seen:
                texts.append(text)
                seen.add(text)
        return tuple(texts)

    def _runtime_need_id_for_binding(self, example: TrajectoryExample, binding: Any) -> str:
        owner = binding.owner_cell
        if owner is None:
            return binding.need_id
        need_slot = self._binding_slot_schedule(example).get((owner.identifier, binding.need_id))
        if need_slot is None:
            return binding.need_id
        runtime_owner = self._teacher_runtime_ids(example).get(owner.identifier)
        if runtime_owner is None:
            return binding.need_id
        return f"need:{runtime_owner}:{need_slot}"

    def _percept_target_masks(
        self,
        routes: tuple[CIDRolloutBindingRoute, ...],
        *,
        cell_slots: Mapping[str, int],
        display_length: int,
        thought_slots: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        return build_percept_routing_masks(
            tuple(route.target_cells for route in routes),
            tuple(route.target_display for route in routes),
            cell_slots=cell_slots,
            thought_slots=thought_slots,
            display_length=display_length,
            device=device,
        )

    @staticmethod
    def _percept_route(
        binding: Any,
        *,
        rollout_routes: Mapping[str, CIDRolloutBindingRoute],
        closed_loop: bool,
        runtime_ids_by_teacher: Mapping[str, str],
    ) -> CIDRolloutBindingRoute:
        if not closed_loop:
            return CIDRolloutBindingRoute(
                need_id=binding.need_id,
                target_cells=tuple(
                    ObjectRef.cell(runtime_ids_by_teacher[target.identifier])
                    for target in binding.target_cells
                    if target.identifier in runtime_ids_by_teacher
                ),
                target_display=binding.target_display,
            )
        predicted = next(
            (
                route
                for route in rollout_routes.values()
                if (route.replay_binding_id or route.need_id) == binding.need_id
            ),
            None,
        )
        if predicted is not None:
            return predicted
        # A legacy/manually constructed rollout state may carry only executable IDs.
        # Never recover teacher multi-region routes in closed loop: the runtime always
        # routes to the live owner at minimum, while an empty display route is its
        # global-display fallback.
        owner = binding.owner_cell
        runtime_owner = None if owner is None else runtime_ids_by_teacher.get(owner.identifier)
        return CIDRolloutBindingRoute(
            need_id=binding.need_id,
            target_cells=(() if runtime_owner is None else (ObjectRef.cell(runtime_owner),)),
            target_display=(),
        )

    @staticmethod
    def _runtime_source_descriptors(example: TrajectoryExample) -> tuple[SourceDescriptor, ...]:
        return tuple(
            SourceDescriptor(
                name=str(raw["name"]),
                description=str(raw.get("description", "")),
                arguments=tuple(
                    ArgumentDescriptor(
                        name=str(argument["name"]),
                        kind=str(argument.get("kind", "any")),
                        description=str(argument.get("description", "")),
                        required=bool(argument.get("required", True)),
                    )
                    for argument in raw.get("arguments", ())
                ),
                cacheable=bool(raw.get("cacheable", True)),
                dynamic=bool(raw.get("dynamic", False)),
                streamable=bool(raw.get("streamable", False)),
                versioned=bool(raw.get("versioned", False)),
                accepts_partial_arguments=bool(raw.get("accepts_partial_arguments", False)),
                promote_results_to_fact=bool(raw.get("promote_results_to_fact", False)),
            )
            for raw in example.source_descriptors
        )

    def _runtime_argument_catalog(
        self, example: TrajectoryExample
    ) -> ClosedWorldMaterializationCatalog:
        cached = self._cached_trajectory(self._runtime_argument_catalog_cache, example)
        if cached is not None:
            return cached[1]
        arguments: list[ArgumentCandidate] = []
        seen: set[tuple[str, str, str]] = set()
        for binding in example.binding_targets:
            for name, value in binding.arguments.items():
                encoded = stable_text(value)
                key = (binding.source, str(name), encoded)
                if key in seen:
                    continue
                seen.add(key)
                arguments.append(
                    ArgumentCandidate(
                        source=binding.source,
                        name=str(name),
                        value=value,
                        embedding=self.text_encoder.encode_one(encoded, detach=True),
                    )
                )
        catalog = ClosedWorldMaterializationCatalog(arguments=tuple(arguments))
        self._remember_trajectory(self._runtime_argument_catalog_cache, example, catalog)
        return catalog

    @staticmethod
    def _materialization_output_view(
        output: CIDTensorOutput,
        *,
        thought_slots: int,
        display_length: int,
        source_count: int,
    ) -> CIDTensorOutput:
        """Crop collated padding before applying per-example runtime materialization."""

        return replace(
            output,
            thought_semantic=output.thought_semantic[:, :thought_slots],
            need_logits=output.need_logits[:, :thought_slots],
            source_logits=output.source_logits[:, :thought_slots, :, :source_count],
            need_target_cell_logits=output.need_target_cell_logits[
                :, :thought_slots, :, :thought_slots
            ],
            need_target_display_logits=output.need_target_display_logits[
                :, :thought_slots, :, :display_length
            ],
            argument_presence_logits=output.argument_presence_logits[:, :thought_slots],
            argument_query=output.argument_query[:, :thought_slots],
            refresh_logits=output.refresh_logits[:, :thought_slots],
        )

    @staticmethod
    def _runtime_materialization_thought(
        output: CIDTensorOutput,
        *,
        runtime_cell_ids: tuple[str | None, ...],
        live_slots: Tensor,
        batch_index: int,
    ) -> CognitiveField:
        if len(runtime_cell_ids) != live_slots.shape[0]:
            raise ValueError("runtime cell identity does not match rollout thought geometry")
        # Need materialization only consumes cell identity/liveness. Avoid copying each
        # hidden vector to CPU, which would introduce one accelerator synchronization per slot.
        semantic = (0.0,) * int(output.thought_semantic.shape[-1])
        cells: list[CognitiveCell] = []
        for slot in range(live_slots.shape[0]):
            if bool(live_slots[slot]):
                cell_id = runtime_cell_ids[slot]
                if cell_id is None:
                    raise ValueError("live rollout slot is missing runtime cell identity")
                cells.append(
                    CognitiveCell(
                        semantic=semantic,
                        cell_id=cell_id,
                        lifecycle=CellLifecycle.ACTIVE,
                    )
                )
            else:
                cells.append(CognitiveCell(semantic=semantic))
        return CognitiveField(cells=tuple(cells))

    @staticmethod
    def _matching_replay_binding(
        example: TrajectoryExample,
        *,
        target_step: int,
        source: str,
        arguments: Mapping[str, Any],
        allow_partial: bool = False,
    ) -> Any | None:
        candidates = tuple(
            binding
            for binding in example.binding_targets
            if binding.first_need_step <= target_step
            and binding.source == source
            and (
                dict(binding.arguments) == dict(arguments)
                or (
                    allow_partial
                    and all(
                        name in binding.arguments and binding.arguments[name] == value
                        for name, value in arguments.items()
                    )
                )
            )
        )
        if not candidates:
            return None
        return min(candidates, key=lambda binding: (binding.first_need_step, binding.need_id))

    def predicted_binding_state(
        self,
        example: TrajectoryExample,
        target_step: int,
        *,
        live_slots: Tensor,
        display_active_length: int,
        output: CIDTensorOutput,
        batch_index: int,
        runtime_cell_ids: tuple[str | None, ...] | None = None,
        target_output_slots: Mapping[str, int] | None = None,
    ) -> tuple[
        tuple[str, ...],
        tuple[str, ...],
        tuple[CIDRolloutBindingRoute, ...],
    ]:
        """Decode all model needs with the same materializer used by inference.

        Teacher bindings are used only to decide whether a predicted source+argument work item
        has a replayable observation. They no longer define which need slots are allowed to
        exist, so spurious/wrong-source/wrong-argument needs retain their runtime consequences.
        """

        if live_slots.ndim != 1:
            raise ValueError("predicted binding live-slot mask must be one-dimensional")
        if display_active_length < 0:
            raise ValueError("display_active_length must be non-negative")
        thought_slots = int(live_slots.shape[0])
        if runtime_cell_ids is None:
            if target_output_slots is None:
                raise ValueError("predicted binding materialization requires runtime cell identity")
            teacher_runtime_ids = self._teacher_runtime_ids(example)
            identities: list[str | None] = [None] * thought_slots
            for teacher_id, slot in target_output_slots.items():
                if 0 <= slot < thought_slots and bool(live_slots[slot]):
                    identities[slot] = teacher_runtime_ids.get(teacher_id)
            existing = {cell_id for cell_id in identities if cell_id is not None}
            next_serial = len(teacher_runtime_ids)
            for slot in range(thought_slots):
                if not bool(live_slots[slot]) or identities[slot] is not None:
                    continue
                while f"c{next_serial}" in existing:
                    next_serial += 1
                identities[slot] = f"c{next_serial}"
                existing.add(identities[slot])
                next_serial += 1
            runtime_cell_ids = tuple(identities)
        display_length = min(
            int(output.need_target_display_logits.shape[-1]),
            max(1, display_active_length),
        )
        sources = self._runtime_source_descriptors(example)
        if not sources:
            return (), (), ()
        materialization_output = self._materialization_output_view(
            output,
            thought_slots=thought_slots,
            display_length=display_length,
            source_count=len(sources),
        )
        thought = self._runtime_materialization_thought(
            materialization_output,
            runtime_cell_ids=runtime_cell_ids,
            live_slots=live_slots,
            batch_index=batch_index,
        )
        display_tokens = [self.adapter.mask_token_id] * display_length
        if display_active_length > 0:
            display_tokens[min(display_active_length, display_length) - 1] = self.eos_token_id
        display = DisplayCanvas(
            token_ids=tuple(display_tokens),
            mask_token_id=self.adapter.mask_token_id,
            eos_token_id=self.eos_token_id,
        )
        needs = self.materializer.materialize_needs(
            materialization_output,
            sources=sources,
            thought=thought,
            display=display,
            catalog=self._runtime_argument_catalog(example),
            batch_index=batch_index,
        )
        descriptors = {descriptor.name: descriptor for descriptor in sources}
        active: list[str] = []
        executable: list[str] = []
        routes: list[CIDRolloutBindingRoute] = []
        for need in needs:
            source = need.selected_source()
            if source is None:
                continue
            descriptor = descriptors[source]
            arguments_complete = all(
                name in need.arguments for name in descriptor.required_arguments
            )
            runtime_active = arguments_complete or descriptor.accepts_partial_arguments
            replay = self._matching_replay_binding(
                example,
                target_step=target_step,
                source=source,
                arguments=need.arguments,
                allow_partial=descriptor.accepts_partial_arguments and not arguments_complete,
            )
            active.append(need.need_id)
            if arguments_complete:
                executable.append(need.need_id)
            routes.append(
                CIDRolloutBindingRoute(
                    need_id=need.need_id,
                    target_cells=need.target_cells,
                    target_display=need.target_display,
                    freshness=need.freshness,
                    runtime_active=runtime_active,
                    source=source,
                    arguments=dict(need.arguments),
                    work_key=canonical_work_key(source, need.arguments),
                    replay_binding_id=None if replay is None else replay.need_id,
                )
            )
        return tuple(active), tuple(executable), tuple(routes)

    def _reclaim_rollout_state(self, state: CIDRolloutState, *, step: int) -> CIDRolloutState:
        if not state.runtime_cell_ids:
            return state

        occupancy = state.slot_occupancy[0, :, 0].bool().detach().cpu().tolist()
        lifecycle_indices = state.lifecycle_features[0].argmax(dim=-1).detach().cpu().tolist()
        cells = []
        for slot, occupied in enumerate(occupancy):
            if not occupied:
                cells.append(CognitiveCell(semantic=(0.0,)))
                continue
            cell_id = state.runtime_cell_ids[slot]
            if cell_id is None:
                raise ValueError("occupied rollout slot is missing runtime cell identity")
            cells.append(
                CognitiveCell(
                    semantic=(0.0,),
                    cell_id=cell_id,
                    lifecycle=MODELED_LIFECYCLES[int(lifecycle_indices[slot])],
                )
            )
        field = CognitiveField(
            cells=tuple(cells),
            next_cell_serial=state.next_cell_serial,
        )
        # Neural grounding resolves cell-link targets only among live proposed cells, so a
        # strong link cannot survive onto a RETIRED reclamation candidate across rollout steps.
        # Active/candidate bindings can still pin a tombstone and are carried explicitly.
        pinned = {
            target.identifier
            for route in state.binding_routes
            for target in route.target_cells
        }
        retired_at = dict(state.retired_at)
        selected = retired_reclamation_candidates(
            field,
            retired_at=retired_at,
            step=step,
            pinned_cell_ids=frozenset(pinned),
        )
        if not selected:
            return state

        reclaimed_slots = {slot for slot, _ in selected}
        retained_slots = [
            slot
            for slot, occupied in enumerate(occupancy)
            if occupied and slot not in reclaimed_slots
        ]
        retained_ids = tuple(state.runtime_cell_ids[slot] for slot in retained_slots)
        retained_id_set = {cell_id for cell_id in retained_ids if cell_id is not None}

        def compact(tensor: Tensor, *, fill: float) -> Tensor:
            result = torch.full_like(tensor, fill)
            if retained_slots:
                indices = torch.tensor(retained_slots, device=tensor.device, dtype=torch.long)
                result[:, : len(retained_slots)] = tensor.index_select(1, indices)
            return result

        return replace(
            state,
            thought_semantic=compact(state.thought_semantic, fill=0.0),
            thought_ids=(
                compact(state.thought_ids, fill=self.adapter.mask_token_id)
                if state.thought_ids is not None else None
            ),
            role_features=compact(state.role_features, fill=0.0),
            uncertainty=compact(state.uncertainty, fill=1.0),
            lifecycle_features=compact(state.lifecycle_features, fill=0.0),
            slot_occupancy=compact(state.slot_occupancy, fill=0.0),
            local_noise=compact(state.local_noise, fill=0.0),
            runtime_cell_ids=retained_ids
            + (None,) * (len(state.runtime_cell_ids) - len(retained_ids)),
            retired_at=tuple(
                sorted(
                    (cell_id, retired_step)
                    for cell_id, retired_step in retired_at.items()
                    if cell_id in retained_id_set
                )
            ),
        )

    def _validate_rollout_state(self, state: CIDRolloutState, thought_slots: int) -> None:
        expected_thought = (1, thought_slots, self.adapter.d_model)
        if tuple(state.thought_semantic.shape) != expected_thought:
            raise ValueError("rollout thought semantic shape does not match adapter geometry")
        expected_roles = (
            1,
            thought_slots,
            self.adapter.config.num_roles,
        )
        if tuple(state.role_features.shape) != expected_roles:
            raise ValueError("rollout role feature shape does not match adapter geometry")
        expected_scalar = (1, thought_slots, 1)
        if tuple(state.uncertainty.shape) != expected_scalar:
            raise ValueError("rollout uncertainty shape does not match adapter geometry")
        expected_lifecycle = (1, thought_slots, self.adapter.config.num_lifecycles)
        if tuple(state.lifecycle_features.shape) != expected_lifecycle:
            raise ValueError("rollout lifecycle feature shape does not match adapter geometry")
        if tuple(state.slot_occupancy.shape) != expected_scalar:
            raise ValueError("rollout occupancy shape does not match adapter geometry")
        if tuple(state.local_noise.shape) != expected_scalar:
            raise ValueError("rollout local-noise shape does not match adapter geometry")
        if state.display_ids.ndim != 2 or state.display_ids.shape[0] != 1:
            raise ValueError("rollout display IDs must have shape [1, tokens]")
        if not 0.0 <= state.display_noise_level <= 1.0:
            raise ValueError("rollout display noise level must be in [0, 1]")
        if state.diffusion_step is not None and state.diffusion_step < 0:
            raise ValueError("rollout diffusion step must be non-negative when set")
        replay_observations = dict(state.replay_observation_steps)
        if len(replay_observations) != len(state.replay_observation_steps):
            raise ValueError("rollout replay-observation history must have unique binding IDs")
        if any(step < 0 for step in replay_observations.values()):
            raise ValueError("rollout replay-observation steps must be non-negative")
        if state.next_cell_serial < 0:
            raise ValueError("rollout next cell serial must be non-negative")
        if state.runtime_cell_ids:
            if len(state.runtime_cell_ids) != thought_slots:
                raise ValueError("rollout runtime cell identity does not match adapter geometry")
            occupied = state.slot_occupancy[0, :, 0].bool().tolist()
            if any(
                is_occupied != (cell_id is not None)
                for is_occupied, cell_id in zip(occupied, state.runtime_cell_ids, strict=True)
            ):
                raise ValueError("rollout runtime cell identity does not match occupancy")
            occupied_ids = tuple(
                cell_id for cell_id in state.runtime_cell_ids if cell_id is not None
            )
            if len(occupied_ids) != len(set(occupied_ids)):
                raise ValueError("rollout runtime cell identities must be unique")
            retired_at = dict(state.retired_at)
            if len(retired_at) != len(state.retired_at):
                raise ValueError("rollout retirement timestamps must have unique cell IDs")
            if any(retired_step < 0 for retired_step in retired_at.values()):
                raise ValueError("rollout retirement timestamps must be non-negative")
            unknown_retired = set(retired_at) - set(occupied_ids)
            if unknown_retired:
                raise ValueError("rollout retirement timestamps reference non-occupied cells")
            retired_index = MODELED_LIFECYCLES.index(CellLifecycle.RETIRED)
            slot_by_id = {
                cell_id: slot
                for slot, cell_id in enumerate(state.runtime_cell_ids)
                if cell_id is not None
            }
            if any(
                int(state.lifecycle_features[0, slot_by_id[cell_id]].argmax()) != retired_index
                for cell_id in retired_at
            ):
                raise ValueError("rollout retirement timestamps require RETIRED lifecycle state")

    def _targets(
        self,
        *,
        example: TrajectoryExample,
        source_step: int,
        target_step: int,
        target_by_id: Mapping[str, ThoughtTarget],
        target_output_slots: Mapping[str, int],
        target_vectors: Mapping[str, Tensor],
        display_labels: Tensor,
        display_answer_ids: Tensor | None,
        display_answer_position_mask: Tensor | None,
        display_supervision_mask: Tensor,
        input_occupancy: Tensor,
        input_control: _TrainingTargetControl,
        observed_binding_ids: frozenset[str] | None,
        active_binding_ids: frozenset[str] | None,
        binding_routes: Mapping[str, CIDRolloutBindingRoute] | None,
        input_runtime_cell_ids: tuple[str | None, ...],
        thought_slots: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> CIDTargets:
        c = self.adapter.config
        n = thought_slots
        role_order = tuple(CognitiveRole)
        lifecycle_order = MODELED_LIFECYCLES
        anchor_order = tuple(AnchorKind)
        relation_order = tuple(LinkRelation)
        object_order = tuple(ObjectKind)
        freshness_order = tuple(FreshnessDemand)
        final_step = max((target.step for target in example.thought_targets), default=target_step)
        runtime_cell_slots = {
            cell_id: slot
            for slot, cell_id in enumerate(input_runtime_cell_ids)
            if cell_id is not None
        }
        if observed_binding_ids is None:
            waiting_cells, available_cells = self._binding_lifecycle_cells(example, target_step)
            waiting_slots: set[int] = set()
            available_slots: set[int] = set()
            waiting_equilibrium = any(
                target.lifecycle is CellLifecycle.WAITING for target in target_by_id.values()
            )
        else:
            waiting_cells = set()
            available_cells = set()
            waiting_slots = set()
            available_slots = set()
            del active_binding_ids
            routes = binding_routes or {}
            for route in routes.values():
                if not route.runtime_active:
                    continue
                replay_id = route.replay_binding_id or route.need_id
                destination = (
                    available_cells if replay_id in observed_binding_ids else waiting_cells
                )
                destination.update(target.identifier for target in route.target_cells)
                slot_destination = (
                    available_slots if replay_id in observed_binding_ids else waiting_slots
                )
                slot_destination.update(
                    runtime_cell_slots[target.identifier]
                    for target in route.target_cells
                    if target.identifier in runtime_cell_slots
                )
            # Closed-loop equilibrium must reflect the binding state the model actually
            # materialized. A teacher WAITING label cannot make a failed/missing need look
            # like a valid asynchronous equilibrium.
            waiting_equilibrium = bool(waiting_cells)

        label_device = torch.device("cpu") if device.type == "cuda" else device
        thought_target = torch.zeros((1, n, self.adapter.d_model), device=device, dtype=dtype)
        thought_mask = torch.zeros((1, n), device=label_device, dtype=torch.bool)
        convergence_targets = torch.tensor(
            [float(target_step == final_step or waiting_equilibrium)],
            device=label_device,
            dtype=dtype,
        )
        allocation_targets = torch.zeros((1, n), device=label_device, dtype=dtype)
        allocation_mask = ~input_occupancy.squeeze(-1).bool()
        role_targets = torch.zeros((1, n, c.num_roles), device=label_device, dtype=dtype)
        uncertainty = torch.ones((1, n, 1), device=label_device, dtype=dtype)
        noise_delta = torch.zeros((1, n, 1), device=label_device, dtype=dtype)
        lifecycle = torch.full((1, n), -100, device=label_device, dtype=torch.long)
        need_targets = torch.zeros((1, n, c.max_need_slots), device=label_device, dtype=dtype)
        source_targets = torch.full(
            (1, n, c.max_need_slots), -100, device=label_device, dtype=torch.long
        )
        need_target_cell_targets = torch.zeros(
            (1, n, c.max_need_slots, n), device=device, dtype=dtype
        )
        need_target_cell_mask = torch.zeros(
            (1, n, c.max_need_slots, n), device=device, dtype=torch.bool
        )
        display_width = display_labels.shape[1]
        need_target_display_targets = torch.zeros(
            (1, n, c.max_need_slots, display_width), device=device, dtype=dtype
        )
        need_target_display_mask = torch.zeros(
            (1, n, c.max_need_slots, display_width), device=device, dtype=torch.bool
        )
        revision_targets = torch.full((1, n), -100, device=label_device, dtype=torch.long)
        refresh_targets = torch.full(
            (1, n, c.max_need_slots), -100, device=label_device, dtype=torch.long
        )

        argument_presence_targets = torch.zeros(
            (1, n, c.max_need_slots, c.max_argument_slots), device=label_device, dtype=dtype
        )
        argument_presence_mask = torch.zeros(
            (1, n, c.max_need_slots, c.max_argument_slots),
            device=label_device,
            dtype=torch.bool,
        )
        argument_embeddings = torch.zeros(
            (1, n, c.max_need_slots, c.max_argument_slots, self.adapter.d_model),
            device=device,
            dtype=dtype,
        )
        argument_mask = torch.zeros(
            (1, n, c.max_need_slots, c.max_argument_slots),
            device=label_device,
            dtype=torch.bool,
        )
        anchor_presence_targets = torch.zeros(
            (1, n, c.max_anchor_slots), device=label_device, dtype=dtype
        )
        anchor_presence_mask = torch.zeros(
            (1, n, c.max_anchor_slots), device=label_device, dtype=torch.bool
        )
        anchor_kind_targets = torch.full(
            (1, n, c.max_anchor_slots), -100, device=label_device, dtype=torch.long
        )
        anchor_embeddings = torch.zeros(
            (1, n, c.max_anchor_slots, self.adapter.d_model), device=device, dtype=dtype
        )
        anchor_mask = torch.zeros((1, n, c.max_anchor_slots), device=label_device, dtype=torch.bool)
        link_presence_targets = torch.zeros(
            (1, n, c.max_link_slots), device=label_device, dtype=dtype
        )
        link_presence_mask = torch.zeros(
            (1, n, c.max_link_slots), device=label_device, dtype=torch.bool
        )
        link_relation_targets = torch.full(
            (1, n, c.max_link_slots), -100, device=label_device, dtype=torch.long
        )
        link_target_kind_targets = torch.full(
            (1, n, c.max_link_slots), -100, device=label_device, dtype=torch.long
        )
        link_target_embeddings = torch.zeros(
            (1, n, c.max_link_slots, self.adapter.d_model), device=device, dtype=dtype
        )
        link_mask = torch.zeros((1, n, c.max_link_slots), device=label_device, dtype=torch.bool)

        allocation_target_slots: list[int] = []
        for cell_id, target in target_by_id.items():
            slot = target_output_slots[cell_id]
            thought_target[0, slot] = target_vectors[cell_id]
            thought_mask[0, slot] = True
            uncertainty[0, slot, 0] = target.uncertainty
            for role_index, role in enumerate(role_order):
                role_targets[0, slot, role_index] = target.roles.get(role, 0.0)
            actually_occupied = input_control.occupancy[slot]
            runtime_cell_id = (
                input_runtime_cell_ids[slot] if slot < len(input_runtime_cell_ids) else None
            )
            if not actually_occupied:
                # A newly allocated cell cannot become STABLE/RETIRED in the same runtime
                # update. Train the lifecycle head on the effective hard-gated state:
                # WAITING when an unresolved binding already targets it, otherwise ACTIVE.
                allocation_targets[0, slot] = 1.0
                allocation_target_slots.append(slot)
                noise_delta[0, slot, 0] = target.noise - 1.0
                effective_lifecycle = (
                    CellLifecycle.WAITING
                    if target.lifecycle is CellLifecycle.WAITING
                    and (
                        slot in waiting_slots
                        if observed_binding_ids is not None
                        else cell_id in waiting_cells
                    )
                    else CellLifecycle.ACTIVE
                )
                lifecycle[0, slot] = lifecycle_order.index(effective_lifecycle)
                revision_targets[0, slot] = int(RevisionAction.KEEP)
            else:
                diffusion_delta = target.noise - input_control.noise_level[slot]
                noise_delta[0, slot, 0] = diffusion_delta
                state_delta = target.noise - input_control.state_noise[slot]
                if state_delta > 1e-6:
                    revision_action = RevisionAction.REOPEN
                elif state_delta < -1e-6:
                    revision_action = RevisionAction.STABILIZE
                else:
                    revision_action = RevisionAction.KEEP
                revision_targets[0, slot] = int(revision_action)

                current_lifecycle = (
                    lifecycle_order[input_control.lifecycle_indices[slot]]
                    if input_control.lifecycle_present[slot]
                    else CellLifecycle.ACTIVE
                )
                signals = LifecycleTransitionSignals(
                    waiting_cells=(
                        frozenset((runtime_cell_id,))
                        if runtime_cell_id is not None and slot in waiting_slots
                        else frozenset()
                    )
                    if observed_binding_ids is not None
                    else frozenset(waiting_cells),
                    available_cells=(
                        frozenset((runtime_cell_id,))
                        if runtime_cell_id is not None and slot in available_slots
                        else frozenset()
                    )
                    if observed_binding_ids is not None
                    else frozenset(available_cells),
                    reopen_cells=(
                        frozenset(((runtime_cell_id or cell_id),))
                        if revision_action is RevisionAction.REOPEN
                        else frozenset()
                    ),
                )
                # Resolve against the state actually presented to the model. During
                # self-rollout this may differ from the teacher snapshot, and using the
                # teacher lifecycle here creates contradictory closed-loop labels.
                effective_lifecycle = LifecycleTransitionController.resolve(
                    cell_id=runtime_cell_id or cell_id,
                    current=current_lifecycle,
                    proposed=target.lifecycle,
                    signals=signals,
                )
                lifecycle[0, slot] = lifecycle_order.index(effective_lifecycle)

        self._validate_allocation_target_slots(
            input_control.occupancy,
            allocation_target_slots,
        )

        target_slots = set(target_output_slots.values())
        retired_index = lifecycle_order.index(CellLifecycle.RETIRED)
        for slot, occupied in enumerate(input_control.occupancy):
            if occupied and slot not in target_slots:
                # Over-allocation is a structural rollout error. Teach the lifecycle head to
                # retire the extra occupied cell rather than silently carrying it forever.
                lifecycle[0, slot] = retired_index

        routed_thought_mask = thought_mask[0].to(device=device) | input_occupancy[0, :, 0].bool()
        source_names = tuple(str(item.get("name", "")) for item in example.source_descriptors)
        binding_slots = self._binding_slot_schedule(example)
        bindings = tuple(
            binding for binding in example.binding_targets if binding.first_need_step <= target_step
        )
        for binding in bindings:
            if binding.source not in source_names:
                raise ValueError(f"binding target references unknown source {binding.source!r}")
            source_index = source_names.index(binding.source)
            descriptor = example.source_descriptors[source_index]
            declared_arguments = tuple(descriptor.get("arguments", ()))
            need_is_active = not (
                binding.freshness is FreshnessDemand.ONCE
                and (
                    binding.need_id in observed_binding_ids
                    if observed_binding_ids is not None
                    else _binding_observation_available(example, binding, target_step)
                )
            )
            owner = binding.owner_cell
            if owner is None:
                continue
            slot = target_output_slots.get(owner.identifier)
            if slot is None or not need_is_active:
                continue
            need_slot = binding_slots[(owner.identifier, binding.need_id)]
            need_targets[0, slot, need_slot] = binding.confidence
            source_targets[0, slot, need_slot] = source_index
            refresh_targets[0, slot, need_slot] = freshness_order.index(binding.freshness)
            need_target_cell_mask[0, slot, need_slot] = (
                routed_thought_mask
            )
            need_target_cell_targets[0, slot, need_slot, slot] = 1.0
            for cell_ref in binding.target_cells:
                target_slot = target_output_slots.get(cell_ref.identifier)
                if target_slot is not None:
                    need_target_cell_targets[0, slot, need_slot, target_slot] = 1.0
            need_target_display_mask[0, slot, need_slot] = display_supervision_mask[0]
            for display_ref in binding.target_display:
                if display_ref.span is None:
                    continue
                start, end = display_ref.span
                start = max(0, min(start, display_width))
                end = max(start, min(end, display_width))
                need_target_display_targets[0, slot, need_slot, start:end] = 1.0
            for argument_slot, argument in enumerate(declared_arguments[: c.max_argument_slots]):
                argument_presence_mask[0, slot, need_slot, argument_slot] = True
                name = str(argument.get("name", ""))
                available_step = binding.argument_steps.get(
                    name,
                    binding.executable_step,
                )
                executable = (
                    available_step is not None
                    and target_step >= available_step
                    and name in binding.arguments
                )
                if executable:
                    argument_presence_targets[0, slot, need_slot, argument_slot] = 1.0
                    argument_embeddings[0, slot, need_slot, argument_slot] = (
                        self.text_encoder.encode_one(
                            stable_text(binding.arguments[name]), detach=True
                        )
                    )
                    argument_mask[0, slot, need_slot, argument_slot] = True

        grounding_by_cell = {
            item.cell_id: item for item in example.grounding_targets if item.step == target_step
        }
        for cell_id, slot in target_output_slots.items():
            anchor_presence_mask[0, slot] = True
            link_presence_mask[0, slot] = True
            grounding = grounding_by_cell.get(cell_id)
            if grounding is None:
                continue
            if len(grounding.anchors) > c.max_anchor_slots:
                raise ValueError("grounding target exceeds configured anchor slot capacity")
            runtime_links = tuple(
                link
                for link in grounding.links
                if link.target.kind is not ObjectKind.CELL
                or (
                    link.target.identifier in target_by_id
                    and target_by_id[link.target.identifier].lifecycle is not CellLifecycle.RETIRED
                )
            )
            if len(runtime_links) > c.max_link_slots:
                raise ValueError("grounding target exceeds configured link slot capacity")
            for index, anchor in enumerate(grounding.anchors):
                anchor_presence_targets[0, slot, index] = 1.0
                anchor_kind_targets[0, slot, index] = anchor_order.index(anchor.kind)
                anchor_embeddings[0, slot, index] = self.text_encoder.encode_one(
                    anchor.canonical_key, detach=True
                )
                anchor_mask[0, slot, index] = True
            for index, link in enumerate(runtime_links):
                link_presence_targets[0, slot, index] = 1.0
                link_relation_targets[0, slot, index] = relation_order.index(link.relation)
                link_target_kind_targets[0, slot, index] = object_order.index(link.target.kind)
                if link.target.kind is ObjectKind.CELL:
                    link_target_embeddings[0, slot, index] = target_vectors[link.target.identifier]
                else:
                    link_target_embeddings[0, slot, index] = self.text_encoder.encode_one(
                        _object_text(link.target), detach=True
                    )
                link_mask[0, slot, index] = True

        # Pack scalar targets by dtype: at most three H2D transfers instead of
        # one synchronous copy per field. Keep the original per-field shapes.
        scalar_labels = (
            thought_mask,
            convergence_targets,
            allocation_targets,
            role_targets,
            uncertainty,
            noise_delta,
            lifecycle,
            need_targets,
            source_targets,
            argument_presence_targets,
            argument_presence_mask,
            argument_mask,
            revision_targets,
            refresh_targets,
            anchor_presence_targets,
            anchor_presence_mask,
            anchor_kind_targets,
            anchor_mask,
            link_presence_targets,
            link_presence_mask,
            link_relation_targets,
            link_target_kind_targets,
            link_mask,
        )
        if label_device != device:
            by_dtype: dict[torch.dtype, list[int]] = {}
            for index, tensor in enumerate(scalar_labels):
                by_dtype.setdefault(tensor.dtype, []).append(index)
            transferred = list(scalar_labels)
            for indices in by_dtype.values():
                packed = torch.cat(tuple(scalar_labels[i].reshape(-1) for i in indices))
                packed = packed.to(device=device, non_blocking=True)
                offset = 0
                for index in indices:
                    original = scalar_labels[index]
                    end = offset + original.numel()
                    transferred[index] = packed[offset:end].view(original.shape)
                    offset = end
            scalar_labels = tuple(transferred)
        (
            thought_mask,
            convergence_targets,
            allocation_targets,
            role_targets,
            uncertainty,
            noise_delta,
            lifecycle,
            need_targets,
            source_targets,
            argument_presence_targets,
            argument_presence_mask,
            argument_mask,
            revision_targets,
            refresh_targets,
            anchor_presence_targets,
            anchor_presence_mask,
            anchor_kind_targets,
            anchor_mask,
            link_presence_targets,
            link_presence_mask,
            link_relation_targets,
            link_target_kind_targets,
            link_mask,
        ) = scalar_labels

        return CIDTargets(
            thought_semantic=thought_target,
            thought_mask=thought_mask,
            convergence_targets=convergence_targets,
            allocation_targets=allocation_targets,
            allocation_mask=allocation_mask,
            display_ids=display_labels,
            display_answer_ids=display_answer_ids,
            display_answer_position_mask=display_answer_position_mask,
            role_targets=role_targets,
            uncertainty=uncertainty,
            noise_delta=noise_delta,
            lifecycle=lifecycle,
            need_targets=need_targets,
            source_targets=source_targets,
            need_target_cell_targets=need_target_cell_targets,
            need_target_cell_mask=need_target_cell_mask,
            need_target_display_targets=need_target_display_targets,
            need_target_display_mask=need_target_display_mask,
            argument_presence_targets=argument_presence_targets,
            argument_presence_mask=argument_presence_mask,
            argument_embeddings=argument_embeddings,
            argument_mask=argument_mask,
            revision_targets=revision_targets,
            refresh_targets=refresh_targets,
            anchor_presence_targets=anchor_presence_targets,
            anchor_presence_mask=anchor_presence_mask,
            anchor_kind_targets=anchor_kind_targets,
            anchor_embeddings=anchor_embeddings,
            anchor_mask=anchor_mask,
            link_presence_targets=link_presence_targets,
            link_presence_mask=link_presence_mask,
            link_relation_targets=link_relation_targets,
            link_target_kind_targets=link_target_kind_targets,
            link_target_embeddings=link_target_embeddings,
            link_mask=link_mask,
        )

    @staticmethod
    def _runtime_diffusion_step(example: TrajectoryExample, source_step: int) -> int:
        if source_step <= 0:
            return 0
        arrivals = [
            event.arrival_step for event in example.events if event.arrival_step <= source_step
        ]
        epoch_start = max(arrivals, default=0)
        return max(0, source_step - epoch_start)

    @staticmethod
    def _training_target_control_snapshot(
        input_occupancy: Tensor,
        input_lifecycle_features: Tensor,
        input_noise_level: Tensor,
        input_state_noise: Tensor,
    ) -> _TrainingTargetControl:
        if input_occupancy.ndim != 3 or input_occupancy.shape[0] != 1:
            raise ValueError("training target occupancy must have shape [1, slots, 1]")
        slot_count = input_occupancy.shape[1]
        if input_occupancy.shape[2] != 1:
            raise ValueError("training target occupancy must have shape [1, slots, 1]")
        if input_noise_level.shape != input_occupancy.shape:
            raise ValueError("training target noise level must match occupancy")
        if input_state_noise.shape != input_occupancy.shape:
            raise ValueError("training target state noise must match occupancy")
        if input_lifecycle_features.shape[:2] != (1, slot_count):
            raise ValueError("training target lifecycle geometry must match occupancy")

        lifecycle_indices = input_lifecycle_features.argmax(dim=-1)
        lifecycle_present = input_lifecycle_features.abs().sum(dim=-1).ne(0)
        snapshot = torch.stack(
            (
                input_occupancy[0, :, 0].bool().float(),
                input_noise_level[0, :, 0].float(),
                input_state_noise[0, :, 0].float(),
                lifecycle_indices[0].float(),
                lifecycle_present[0].float(),
            ),
            dim=-1,
        ).detach().cpu().tolist()
        return _TrainingTargetControl(
            occupancy=tuple(bool(row[0]) for row in snapshot),
            noise_level=tuple(float(row[1]) for row in snapshot),
            state_noise=tuple(float(row[2]) for row in snapshot),
            lifecycle_indices=tuple(int(row[3]) for row in snapshot),
            lifecycle_present=tuple(bool(row[4]) for row in snapshot),
        )

    @staticmethod
    def _runtime_realisable_target_output_slots(
        teacher_slots: Mapping[str, int],
        occupied: tuple[bool, ...],
    ) -> dict[str, int]:
        """Align closed-loop teacher cells with the runtime's first-free allocator."""

        slot_count = len(occupied)
        retained: dict[str, int] = {}
        recovery: list[tuple[int, str]] = []
        for cell_id, slot in teacher_slots.items():
            if not 0 <= slot < slot_count:
                raise ValueError("teacher target slot is outside runtime capacity")
            if occupied[slot]:
                retained[cell_id] = slot
            else:
                recovery.append((slot, cell_id))

        free_slots = [slot for slot, is_occupied in enumerate(occupied) if not is_occupied]
        if len(recovery) > len(free_slots):
            raise CIDRolloutRecoveryError(
                "closed-loop teacher target exceeds available runtime slots"
            )

        remapped = dict(retained)
        for (_, cell_id), slot in zip(
            sorted(recovery),
            free_slots[: len(recovery)],
            strict=True,
        ):
            remapped[cell_id] = slot
        return remapped

    @staticmethod
    def _validate_allocation_target_slots(
        occupied: tuple[bool, ...],
        target_slots: list[int],
    ) -> None:
        if len(target_slots) > DEFAULT_MAX_ALLOCATIONS_PER_STEP:
            raise CIDRolloutRecoveryError("teacher transition exceeds runtime allocation limit")
        if len(target_slots) != len(set(target_slots)):
            raise ValueError("teacher allocation targets contain duplicate physical slots")
        free_slots = [slot for slot, is_occupied in enumerate(occupied) if not is_occupied]
        expected = free_slots[: len(target_slots)]
        if sorted(target_slots) != expected:
            raise ValueError(
                "teacher allocation targets are not realizable by the runtime first-free decoder"
            )

    @staticmethod
    def _binding_lifecycle_cells(
        example: TrajectoryExample, target_step: int
    ) -> tuple[set[str], set[str]]:
        waiting: set[str] = set()
        available: set[str] = set()
        for binding in example.binding_targets:
            if binding.first_need_step > target_step:
                continue
            observation_available = _binding_observation_available(example, binding, target_step)
            # A visible observation resolves the external need but must still mark its
            # target cells as available so the runtime lifecycle gate can release
            # WAITING -> ACTIVE on this transition.  Only unresolved needs contribute
            # waiting targets.
            if observation_available:
                available.update(target.identifier for target in binding.target_cells)
                continue
            waiting.update(target.identifier for target in binding.target_cells)
        return waiting, available

    def _binding_slot_schedule(self, example: TrajectoryExample) -> dict[tuple[str, str], int]:
        by_cell: dict[str, list[Any]] = {}
        for binding in example.binding_targets:
            owner = binding.owner_cell
            if owner is not None:
                by_cell.setdefault(owner.identifier, []).append(binding)

        schedule: dict[tuple[str, str], int] = {}
        for cell_id, bindings in by_cell.items():
            ordered = sorted(bindings, key=lambda item: (item.first_need_step, item.need_id))
            if len(ordered) > self.adapter.config.max_need_slots:
                raise ValueError(
                    f"cell {cell_id!r} requires {len(ordered)} information-need slots but "
                    f"adapter supports {self.adapter.config.max_need_slots}"
                )
            for need_slot, binding in enumerate(ordered):
                schedule[(cell_id, binding.need_id)] = need_slot
        return schedule

    def _thought_snapshot(
        self,
        example: TrajectoryExample,
        step: int,
    ) -> tuple[ThoughtTarget, ...]:
        if step < 0:
            return ()
        transitions, _ = self._teacher_runtime_replay(example)
        transition = transitions.get(step - 1)
        if transition is None:
            raise ValueError(f"trajectory has no thought targets for step {step}")
        return transition.target

    def _trajectory_thought_capacity(self, example: TrajectoryExample) -> int:
        maximum = self.adapter.config.max_thought_slots
        peak = max(
            (
                len({target.cell_id for target in example.thought_targets if target.step == step})
                for step in {target.step for target in example.thought_targets}
            ),
            default=1,
        )
        if peak > maximum:
            raise ValueError(
                f"trajectory requires {peak} simultaneous thought slots but adapter "
                f"supports {maximum}"
            )
        return maximum

    def _teacher_runtime_transition(
        self, example: TrajectoryExample, source_step: int
    ) -> _TeacherRuntimeTransition:
        transitions, _ = self._teacher_runtime_replay(example)
        try:
            return transitions[source_step]
        except KeyError as exc:
            raise ValueError(
                f"trajectory has no trainable transition from step {source_step}"
            ) from exc

    def _teacher_runtime_ids(self, example: TrajectoryExample) -> dict[str, str]:
        _, runtime_ids = self._teacher_runtime_replay(example)
        return dict(runtime_ids)

    def _teacher_runtime_replay(
        self, example: TrajectoryExample
    ) -> tuple[dict[int, _TeacherRuntimeTransition], dict[str, str]]:
        # The current example must stay alive while its replay is cached.
        # An integer id is unsafe with streaming microbatch materialization.
        cached = self._cached_trajectory(self._teacher_runtime_replay_cache, example)
        if cached is not None:
            return cached[1], cached[2]

        capacity = self._trajectory_thought_capacity(example)
        steps = sorted({target.step for target in example.thought_targets})
        if not steps and example.metadata.get("cid_language_sft"):
            steps = [0]
        if not steps or steps[0] != 0 or steps != list(range(steps[-1] + 1)):
            raise ValueError("thought trajectory steps must be contiguous and start at zero")

        field = CognitiveField.empty(capacity, 1)
        teacher_to_runtime: dict[str, str] = {}
        runtime_ids: dict[str, str] = {}
        cell_targets: dict[str, ThoughtTarget] = {}
        retired_at: dict[str, int] = {}
        transitions: dict[int, _TeacherRuntimeTransition] = {}

        for target_step in steps:
            pinned_runtime_ids = self._teacher_reclamation_pins(
                example,
                source_step=target_step - 1,
                field=field,
                teacher_to_runtime=teacher_to_runtime,
            )
            selected = retired_reclamation_candidates(
                field,
                retired_at=retired_at,
                step=target_step,
                pinned_cell_ids=pinned_runtime_ids,
            )
            if selected:
                runtime_to_teacher = {
                    runtime_id: teacher_id for teacher_id, runtime_id in teacher_to_runtime.items()
                }
                for _, runtime_id in selected:
                    teacher_id = runtime_to_teacher[runtime_id]
                    field = field.reclaim(runtime_id)
                    del teacher_to_runtime[teacher_id]
                    del cell_targets[teacher_id]
                    retired_at.pop(runtime_id, None)
                field = field.compact()

            current = tuple(
                sorted(
                    (
                        replace(
                            cell_targets[teacher_id],
                            slot=field.slot_of(runtime_id),
                            lifecycle=field.get(runtime_id).lifecycle,
                        )
                        for teacher_id, runtime_id in teacher_to_runtime.items()
                    ),
                    key=lambda target: target.slot,
                )
            )
            input_runtime_cell_ids = tuple(
                cell.cell_id if cell.occupied else None for cell in field.cells
            )
            input_next_cell_serial = field.next_cell_serial
            input_retired_at = tuple(sorted(retired_at.items()))

            raw_target = tuple(
                sorted(
                    (target for target in example.thought_targets if target.step == target_step),
                    key=lambda target: target.cell_id,
                )
            )
            raw_by_id = {target.cell_id: target for target in raw_target}
            target_ids = set(raw_by_id)

            removed_live = {
                teacher_id
                for teacher_id, runtime_id in teacher_to_runtime.items()
                if teacher_id not in target_ids
                and field.get(runtime_id).lifecycle is not CellLifecycle.RETIRED
            }
            if removed_live:
                names = ", ".join(sorted(removed_live))
                raise ValueError(
                    f"thought trajectory removed live cells without retirement: {names}"
                )

            new_ids = sorted(target_ids - set(teacher_to_runtime))
            for teacher_id in new_ids:
                if teacher_id in runtime_ids:
                    raise ValueError(
                        f"reclaimed thought cell {teacher_id!r} cannot reappear "
                        "with the same identity"
                    )
                field, runtime_id = field.allocate()
                teacher_to_runtime[teacher_id] = runtime_id
                runtime_ids[teacher_id] = runtime_id

            cells = list(field.cells)
            for teacher_id, raw in raw_by_id.items():
                runtime_id = teacher_to_runtime[teacher_id]
                slot = field.slot_of(runtime_id)
                previous = cells[slot].lifecycle
                if previous is CellLifecycle.RETIRED and raw.lifecycle is not CellLifecycle.RETIRED:
                    raise ValueError(
                        f"retired thought cell {teacher_id!r} cannot be reactivated; "
                        "reclaim it and allocate a new cell identity"
                    )
                cells[slot] = replace(cells[slot], lifecycle=raw.lifecycle)
                if raw.lifecycle is CellLifecycle.RETIRED:
                    retired_at.setdefault(runtime_id, target_step)
                cell_targets[teacher_id] = raw
            field = replace(field, cells=tuple(cells))

            target = tuple(
                sorted(
                    (
                        replace(
                            raw,
                            slot=field.slot_of(teacher_to_runtime[raw.cell_id]),
                        )
                        for raw in raw_target
                    ),
                    key=lambda item: item.slot,
                )
            )
            for target_cell in target:
                cell_targets[target_cell.cell_id] = target_cell
            transitions[target_step - 1] = _TeacherRuntimeTransition(
                current=current,
                target=target,
                target_output_slots={target.cell_id: target.slot for target in target},
                input_runtime_cell_ids=input_runtime_cell_ids,
                input_next_cell_serial=input_next_cell_serial,
                input_retired_at=input_retired_at,
                runtime_ids_by_teacher=dict(runtime_ids),
            )

        self._remember_trajectory(
            self._teacher_runtime_replay_cache, example, transitions, runtime_ids
        )
        return transitions, runtime_ids

    @staticmethod
    def _teacher_reclamation_pins(
        example: TrajectoryExample,
        *,
        source_step: int,
        field: CognitiveField,
        teacher_to_runtime: Mapping[str, str],
    ) -> frozenset[str]:
        if source_step < 0:
            return frozenset()

        pinned_teacher_ids: set[str] = set()
        for binding in example.binding_targets:
            if binding.first_need_step > source_step:
                continue
            if binding.freshness is FreshnessDemand.ONCE and _binding_observation_available(
                example, binding, source_step
            ):
                continue
            pinned_teacher_ids.update(target.identifier for target in binding.target_cells)

        grounding_by_cell = {
            item.cell_id: item for item in example.grounding_targets if item.step == source_step
        }
        for teacher_id, runtime_id in teacher_to_runtime.items():
            if not field.get(runtime_id).live:
                continue
            grounding = grounding_by_cell.get(teacher_id)
            if grounding is None:
                continue
            pinned_teacher_ids.update(
                link.target.identifier
                for link in grounding.links
                if link.target.kind is ObjectKind.CELL and link.relation in STRONG_LINK_RELATIONS
            )

        return frozenset(
            teacher_to_runtime[teacher_id]
            for teacher_id in pinned_teacher_ids
            if teacher_id in teacher_to_runtime
        )

    @staticmethod
    def _fill_missing_runtime_ids(
        runtime_cell_ids: tuple[str | None, ...],
        next_cell_serial: int,
        occupancy: Tensor,
    ) -> tuple[tuple[str | None, ...], int]:
        identities = list(runtime_cell_ids)
        existing = {cell_id for cell_id in identities if cell_id is not None}
        occupied = occupancy[0, :, 0].bool().tolist()
        for slot, is_occupied in enumerate(occupied):
            if not is_occupied:
                identities[slot] = None
                continue
            if identities[slot] is not None:
                continue
            while f"c{next_cell_serial}" in existing:
                next_cell_serial += 1
            identity = f"c{next_cell_serial}"
            identities[slot] = identity
            existing.add(identity)
            next_cell_serial += 1
        return tuple(identities), next_cell_serial

    def _semantic_vectors(self, snapshot: tuple[ThoughtTarget, ...]) -> dict[str, Tensor]:
        return {
            target.cell_id: self.text_encoder.encode_one(target.semantic_text, detach=True)
            for target in snapshot
        }

    def _display_canvas_size(
        self,
        required_tokens: int,
        *,
        rollout_state: CIDRolloutState | None,
        generator: torch.Generator | None = None,
    ) -> int:
        if required_tokens <= 0:
            raise ValueError("display supervision requires at least EOS")
        maximum = self.adapter.config.max_display_tokens
        if required_tokens > maximum:
            raise ValueError(
                f"display target requires {required_tokens} tokens including EOS but "
                f"adapter maximum is {maximum}"
            )
        canvas = self.display_canvas_tokens
        # Grow to the smallest multiple of ``canvas`` that fits, instead of
        # doubling. Doubling overshoots badly on the long-form language rows
        # (a 267-token answer forced the canvas 64 -> 512); rounding to a
        # granularity of ``display_canvas_tokens`` reduces canvas tokens by
        # 20.6% and quadratic attention work by 38.4% on the language mixture
        # while keeping every target fully representable. Semantics are
        # unchanged: the canvas only has to be large enough.
        granularity = max(1, int(self.display_canvas_tokens))
        if required_tokens > canvas:
            canvas = min(
                maximum,
                -(-required_tokens // granularity) * granularity,
            )
            while canvas < required_tokens:
                canvas = min(maximum, canvas + granularity)
        if rollout_state is not None:
            canvas = max(canvas, int(rollout_state.display_ids.shape[1]))
        elif self.display_canvas_slack_max > 1:
            # Training must also visit answers that do not saturate their canvas.
            # Otherwise termination and convergence are learned as a function of
            # saturation, while inference may reserve more cells than it needs.
            # Cover short answers on a range of surplus canvases, but do not
            # multiply a long-form language answer into an oversized canvas.
            # The absolute limit keeps the attention cost bounded; the minimum
            # capacity above still guarantees that no target is truncated.
            slack_limit = min(maximum, max(canvas, self.display_canvas_slack_limit))
            candidates = tuple(
                range(canvas, slack_limit + 1, granularity)
            )
            if len(candidates) > 1:
                index = int(
                    torch.randint(
                        len(candidates),
                        (),
                        generator=generator,
                        device=(
                            generator.device
                            if generator is not None
                            else torch.device("cpu")
                        ),
                    ).item()
                )
                canvas = candidates[index]
        return canvas

    def _display_text(self, example: TrajectoryExample, step: int) -> str:
        for target in example.display_targets:
            if target.step == step:
                if target.text != example.target_display and is_display_process_status(target.text):
                    raise ValueError(
                        "neural contract v4 rejects process-status Display supervision; rebuild "
                        f"example {example.example_id!r} with answer-draft/unresolved Display "
                        "targets"
                    )
                return target.text
        return example.target_display

    @staticmethod
    def _native_full_display_reference(
        example: TrajectoryExample, step: int, target_display: str
    ) -> str | None:
        """Retrieve independently verified complete language supervision.

        Short CID targets specify answer facts, not their verbalization.
        Inventing a response template here would silently teach a new language
        distribution. LFM-native training therefore requires an explicit full
        reference for every causally available, complete Display.
        """
        if DISPLAY_UNKNOWN_MARKER in target_display:
            return None
        step_references = example.metadata.get("native_full_display_by_step", {})
        if not isinstance(step_references, dict):
            raise ValueError("native_full_display_by_step must map steps to replies")
        value = step_references.get(str(step))
        if value is None and target_display == example.target_display:
            value = example.metadata.get("native_full_display")
        if value is None:
            # v1.1 factual references often contain only a value or entity.
            # The language_sft component supplies independent full-reply
            # supervision; an old CID fact must not be relabeled as a full
            # natural-language sentence or block Stage A/B training.
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("provided native full Display reference must be a nonempty string")
        if example.metadata.get("native_full_display_contract") == "source-complete-v1":
            if (
                str(step) not in step_references
                or example.metadata.get("native_full_display_origin") not in {
                    "original_complete_response", "explicit_output_contract",
                }
                or any(event.arrival_step > step for event in example.events)
            ):
                raise ValueError(
                    "source-complete reference requires an explicit causally available step"
                )
            if value.strip() != target_display.strip():
                raise ValueError(
                    "source-complete reference must preserve the original answer verbatim"
                )
            if DISPLAY_UNKNOWN_MARKER in value or "[/Answer]" in value:
                raise ValueError("source-complete reference contains a transport marker")
            return value.strip()
        reviewer = example.metadata.get("native_full_display_reviewer")
        if (
            example.metadata.get("native_full_display_verified") is not True
            or not isinstance(reviewer, str)
            or not reviewer.strip()
        ):
            raise ValueError(
                f"{example.example_id}: native full reply requires independent "
                "verification and a nonempty reviewer"
            )
        reply = value.strip()
        if DISPLAY_UNKNOWN_MARKER in reply or "[/Answer]" in reply:
            raise ValueError("native full reply cannot contain a MASK or internal answer delimiter")
        # Literal inclusion is a cheap factual safeguard, while externally
        # checked semantic paraphrases may explicitly opt in.
        if (
            target_display.strip().casefold() not in reply.casefold()
            and not example.metadata.get("native_full_display_semantic_paraphrase", False)
        ):
            raise ValueError(
                f"{example.example_id}: native full reply lacks reference answer "
                "and has no explicit semantic verification"
            )
        return reply

    def _encode_display_text(self, text: str) -> Tensor:
        if DISPLAY_UNKNOWN_MARKER not in text:
            return self.text_encoder.tokenize(text, add_special_tokens=False)
        parts = text.split(DISPLAY_UNKNOWN_MARKER)
        encoded: list[Tensor] = []
        for index, part in enumerate(parts):
            if part:
                encoded.append(self.text_encoder.tokenize(part, add_special_tokens=False))
            if index + 1 < len(parts):
                encoded.append(
                    torch.tensor(
                        [[self.adapter.mask_token_id]],
                        dtype=torch.long,
                        device=self.text_encoder.device,
                    )
                )
        if not encoded:
            raise ValueError("display text must contain visible text or an unresolved marker")
        return torch.cat(encoded, dim=1)


def _cat_targets(steps: tuple[CIDTrainingStep, ...], name: str) -> Tensor:
    return torch.cat(tuple(getattr(step.targets, name) for step in steps), dim=0)


def _pad_slot_tensors(
    tensors: tuple[Tensor, ...],
    *,
    pad_value: int | float = 0,
) -> Tensor:
    if not tensors:
        raise ValueError("cannot pad an empty slot tensor collection")
    if any(tensor.ndim < 2 or tensor.shape[0] != 1 for tensor in tensors):
        raise ValueError("slot tensors must have shape [1, slots, ...]")
    trailing = tensors[0].shape[2:]
    if any(tensor.shape[2:] != trailing for tensor in tensors):
        raise ValueError("slot tensors in one batch must share trailing dimensions")
    max_slots = max(tensor.shape[1] for tensor in tensors)
    output = tensors[0].new_full((len(tensors), max_slots, *trailing), pad_value)
    for row, tensor in enumerate(tensors):
        output[row, : tensor.shape[1]] = tensor[0]
    return output


def _pad_slot_targets(
    steps: tuple[CIDTrainingStep, ...],
    name: str,
    *,
    pad_value: int | float = 0,
) -> Tensor:
    return _pad_slot_tensors(
        tuple(getattr(step.targets, name) for step in steps),
        pad_value=pad_value,
    )


def _pad_need_cell_targets(
    steps: tuple[CIDTrainingStep, ...],
    name: str,
) -> Tensor:
    tensors = tuple(getattr(step.targets, name) for step in steps)
    if any(tensor.ndim != 4 or tensor.shape[0] != 1 for tensor in tensors):
        raise ValueError("need-cell targets must have shape [1, slots, need_slots, target_slots]")
    need_slots = tensors[0].shape[2]
    if any(tensor.shape[2] != need_slots for tensor in tensors):
        raise ValueError("need-cell targets in one batch must share need-slot capacity")
    if any(tensor.shape[1] != tensor.shape[3] for tensor in tensors):
        raise ValueError("need-cell targets must use the same source and target slot capacity")
    max_slots = max(tensor.shape[1] for tensor in tensors)
    output = tensors[0].new_zeros((len(tensors), max_slots, need_slots, max_slots))
    for row, tensor in enumerate(tensors):
        slots = tensor.shape[1]
        output[row, :slots, :, :slots] = tensor[0]
    return output


def _pad_need_display_targets(
    steps: tuple[CIDTrainingStep, ...],
    name: str,
) -> Tensor:
    tensors = tuple(getattr(step.targets, name) for step in steps)
    if any(tensor.ndim != 4 or tensor.shape[0] != 1 for tensor in tensors):
        raise ValueError("need-display targets must have shape [1, slots, need_slots, display]")
    max_slots = max(tensor.shape[1] for tensor in tensors)
    need_slots = tensors[0].shape[2]
    if any(tensor.shape[2] != need_slots for tensor in tensors):
        raise ValueError("need-display targets in one batch must share need-slot capacity")
    max_display = max(tensor.shape[3] for tensor in tensors)
    output = tensors[0].new_zeros((len(tensors), max_slots, need_slots, max_display))
    for row, tensor in enumerate(tensors):
        output[row, : tensor.shape[1], :, : tensor.shape[3]] = tensor[0]
    return output


def _pad_2d(
    tensors: tuple[Tensor, ...],
    *,
    pad_value: int | float,
) -> tuple[Tensor, Tensor]:
    max_length = max(tensor.shape[1] for tensor in tensors)
    output = tensors[0].new_full((len(tensors), max_length), pad_value)
    padding_mask = torch.ones(
        (len(tensors), max_length),
        dtype=torch.bool,
        device=tensors[0].device,
    )
    for row, tensor in enumerate(tensors):
        if tensor.ndim != 2 or tensor.shape[0] != 1:
            raise ValueError("sequence tensors must have shape [1, length]")
        length = tensor.shape[1]
        output[row, :length] = tensor[0]
        padding_mask[row, :length] = False
    return output, padding_mask


def _pad_3d(tensors: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
    if any(tensor.ndim != 3 or tensor.shape[0] != 1 for tensor in tensors):
        raise ValueError("feature tensors must have shape [1, length, width]")
    width = tensors[0].shape[2]
    if any(tensor.shape[2] != width for tensor in tensors):
        raise ValueError("feature tensors in one batch must have the same width")
    max_length = max(tensor.shape[1] for tensor in tensors)
    output = tensors[0].new_zeros((len(tensors), max_length, width))
    padding_mask = torch.ones(
        (len(tensors), max_length),
        dtype=torch.bool,
        device=tensors[0].device,
    )
    for row, tensor in enumerate(tensors):
        length = tensor.shape[1]
        output[row, :length] = tensor[0]
        padding_mask[row, :length] = False
    return output, padding_mask


def _collate_percept_masks(steps: tuple[CIDTrainingStep, ...], kind: str) -> Tensor | None:
    if kind not in {"thought", "display"}:
        raise ValueError("percept mask kind must be thought or display")
    attribute = f"percept_{kind}_mask"
    masks = tuple(getattr(step.batch, attribute) for step in steps)
    if all(mask is None for mask in masks):
        return None
    query_lengths = tuple(
        step.batch.thought_semantic.shape[1]
        if kind == "thought"
        else step.batch.display_ids.shape[1]
        for step in steps
    )
    percept_lengths = tuple(step.batch.percept_memory.shape[1] for step in steps)
    output = torch.zeros(
        (len(steps), max(query_lengths), max(percept_lengths, default=0)),
        dtype=torch.bool,
        device=steps[0].batch.thought_semantic.device,
    )
    for row, (_step, mask, query_length, percept_length) in enumerate(
        zip(steps, masks, query_lengths, percept_lengths, strict=True)
    ):
        if mask is None:
            output[row, :query_length, :percept_length] = True
            continue
        expected = (1, query_length, percept_length)
        if tuple(mask.shape) != expected:
            raise ValueError(f"{attribute} must have shape {expected}, got {tuple(mask.shape)}")
        output[row, :query_length, :percept_length] = mask[0].to(dtype=torch.bool)
    return output


def _object_text(ref: ObjectRef) -> str:
    if ref.kind is ObjectKind.DISPLAY_SPAN:
        return f"{ref.kind.value}:{ref.span[0]}:{ref.span[1]}"
    return f"{ref.kind.value}:{ref.identifier}"


def trajectory_transitions(
    examples: tuple[TrajectoryExample, ...],
) -> tuple[tuple[TrajectoryExample, int], ...]:
    transitions: list[tuple[TrajectoryExample, int]] = []
    for example in examples:
        steps = (target.step for target in example.thought_targets)
        transitions.extend(
            (example, step)
            for step in training_transition_source_steps(steps, metadata=example.metadata)
        )
    return tuple(transitions)


def trajectory_rollout_windows(
    examples: tuple[TrajectoryExample | TrajectoryExampleIndex, ...],
    *,
    max_horizon: int,
) -> tuple[CIDRolloutWindow, ...]:
    if max_horizon <= 0:
        raise ValueError("max_horizon must be positive")
    for example in examples:
        if isinstance(example, TrajectoryExampleIndex):
            if example.max_age_binding_id is not None:
                raise ValueError(
                    "MAX_AGE freshness cannot be used for neural rollout training until "
                    "trajectory data carries a wall-clock timeline; "
                    f"example={example.example_id!r} binding={example.max_age_binding_id!r}"
                )
            continue
        for binding in example.binding_targets:
            if binding.freshness is FreshnessDemand.MAX_AGE:
                raise ValueError(
                    "MAX_AGE freshness cannot be used for neural rollout training until "
                    "trajectory data carries a wall-clock timeline; "
                    f"example={example.example_id!r} binding={binding.need_id!r}"
                )
    windows: list[CIDRolloutWindow] = []
    for example in examples:
        source_steps = (
            example.training_source_steps
            if isinstance(example, TrajectoryExampleIndex)
            else training_transition_source_steps(
                (target.step for target in example.thought_targets), metadata=example.metadata
            )
        )
        if not source_steps:
            continue
        run: list[int] = [source_steps[0]]
        runs: list[tuple[int, ...]] = []
        for step in source_steps[1:]:
            if step == run[-1] + 1:
                run.append(step)
            else:
                runs.append(tuple(run))
                run = [step]
        runs.append(tuple(run))
        for contiguous in runs:
            if max_horizon == 1:
                windows.extend(
                    CIDRolloutWindow(example=example, source_steps=(step,)) for step in contiguous
                )
            else:
                # Rollout states are detached after every transition, so carrying them
                # through a long trajectory does not retain a BPTT graph. Splitting a
                # trajectory here only injected artificial teacher resets every N steps.
                windows.append(CIDRolloutWindow(example=example, source_steps=contiguous))
    return tuple(windows)


def materialize_indexed_rollout_windows(
    path: str | Path,
    windows: tuple[CIDRolloutWindow, ...],
) -> tuple[CIDRolloutWindow, ...]:
    """Load only the trajectory records retained by a deterministic rollout shard."""

    indexed = tuple(
        window.example for window in windows if isinstance(window.example, TrajectoryExampleIndex)
    )
    if not indexed:
        return windows
    materialized = iter(load_indexed_jsonl(path, indexed))
    result: list[CIDRolloutWindow] = []
    for window in windows:
        if isinstance(window.example, TrajectoryExampleIndex):
            result.append(replace(window, example=next(materialized)))
        else:
            result.append(window)
    try:
        next(materialized)
    except StopIteration:
        return tuple(result)
    raise RuntimeError("indexed rollout materialization produced extra examples")


def _binding_observation_available(
    example: TrajectoryExample,
    binding: Any,
    target_step: int,
) -> bool:
    """Whether this binding's own observation is visible by ``target_step``."""

    return any(
        event.arrival_step <= target_step
        and event.source == binding.source
        and dict(event.arguments) == dict(binding.arguments)
        for event in example.events
    )


def balance_rollout_windows_by_semantic_task(
    windows: tuple[CIDRolloutWindow, ...],
) -> tuple[CIDRolloutWindow, ...]:
    """Importance-weight rollout transitions by semantic task and declared task weight.

    Schedule variants and long trajectories remain fully present, while every semantic task receives
    a total loss mass proportional to ``metadata.training_weight`` (default 1.0).  The global
    transition-weight mean remains exactly one, so component reweighting changes only the mixture
    distribution and does not silently change the optimizer's overall loss scale.
    """

    if not windows:
        return ()
    transition_counts: dict[str, int] = {}
    task_weights: dict[str, float] = {}
    task_ids: list[str] = []
    total_transitions = 0
    for window in windows:
        task_id = str(window.example.metadata.get("semantic_task_id") or window.example.example_id)
        task_weight = float(window.example.metadata.get("training_weight", 1.0))
        if not math.isfinite(task_weight) or task_weight <= 0.0:
            raise ValueError("training_weight must be finite and positive")
        previous_weight = task_weights.get(task_id)
        if previous_weight is not None and not math.isclose(previous_weight, task_weight):
            raise ValueError(f"semantic task {task_id!r} has conflicting training_weight values")
        task_weights[task_id] = task_weight
        count = len(window.source_steps)
        transition_counts[task_id] = transition_counts.get(task_id, 0) + count
        task_ids.append(task_id)
        total_transitions += count
    task_count = len(transition_counts)
    if task_count == 0 or total_transitions == 0:
        return windows
    total_task_weight = sum(task_weights.values())
    weights = {
        task_id: total_transitions * task_weights[task_id] / (total_task_weight * transition_count)
        for task_id, transition_count in transition_counts.items()
    }
    return tuple(
        replace(window, loss_weight=weights[task_id])
        for window, task_id in zip(windows, task_ids, strict=True)
    )


def shard_transitions(
    transitions: tuple[tuple[TrajectoryExample, int], ...],
    *,
    world_size: int,
    rank: int,
    seed: int,
    epoch: int,
    shuffle: bool = True,
) -> tuple[tuple[TrajectoryExample, int], ...]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    if not transitions:
        return ()
    order = list(transitions)
    if shuffle:
        random.Random(seed + epoch).shuffle(order)
    padding = (-len(order)) % world_size
    if padding:
        order.extend(order[:padding])
    return tuple(order[rank::world_size])


def _stage_b_rollout_bucket_key(window: CIDRolloutWindow) -> str:
    key = f"{len(window.source_steps)}:{float(window.loss_weight).hex()}"
    if window.native_revision_course:
        return key + ":native_revision_course"
    if window.native_need_route:
        return key + ":native_need_route"
    return key + (":language_sft" if window.is_language_sft else "")


def stage_b_consumed_windows_by_bucket(
    windows: tuple[CIDRolloutWindow, ...],
    local_windows: tuple[CIDRolloutWindow, ...],
    *,
    local_windows_seen: int,
    world_size: int,
    base_consumed_by_bucket: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Return the consumed canonical prefix for each Stage B bucket.

    Data-order v4 guarantees that all real windows precede zero-gradient padding and
    that rank-local microbatches preserve canonical bucket order. Under those
    conditions ``local_count * world_size`` is the number of consumed canonical
    positions; capping at the real bucket size removes only final padding.
    """

    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if not 0 <= local_windows_seen <= len(local_windows):
        raise ValueError("local_windows_seen is outside the Stage B shard")
    totals: dict[str, int] = {}
    for window in windows:
        key = _stage_b_rollout_bucket_key(window)
        totals[key] = totals.get(key, 0) + 1
    consumed = {key: int(value) for key, value in (base_consumed_by_bucket or {}).items()}
    for key, value in consumed.items():
        if key not in totals or value < 0 or value > totals[key]:
            raise ValueError("invalid Stage B base bucket cursor")
    local_counts: dict[str, int] = {}
    for window in local_windows[:local_windows_seen]:
        if window.is_padding:
            continue
        key = _stage_b_rollout_bucket_key(window)
        local_counts[key] = local_counts.get(key, 0) + 1
    for key, local_count in local_counts.items():
        consumed[key] = min(
            totals[key],
            consumed.get(key, 0) + local_count * world_size,
        )
    return {key: value for key, value in consumed.items() if value}


def _rollout_window_length_key(window: CIDRolloutWindow) -> int:
    if isinstance(window.example, TrajectoryExampleIndex):
        return window.example.rollout_length_key
    display_chars = max(
        (len(target.text) for target in window.example.display_targets),
        default=len(window.example.target_display),
    )
    return len(window.example.prompt) + display_chars


def shard_rollout_windows(
    windows: tuple[CIDRolloutWindow, ...],
    *,
    world_size: int,
    rank: int,
    seed: int,
    epoch: int,
    shuffle: bool = True,
    micro_batch_size: int = 1,
    consumed_windows_by_bucket: Mapping[str, int] | None = None,
    legacy_resume_padding: bool = False,
    length_aware: bool = False,
    zero_gradient_padding: bool = True,
    portable_bucket_order: bool = False,
    balanced_bucket_order: bool = False,
) -> tuple[CIDRolloutWindow, ...]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    if balanced_bucket_order and not portable_bucket_order:
        raise ValueError("balanced bucket order requires portable bucket order")
    if any(window.native_revision_course or window.native_need_route for window in windows) and (
        legacy_resume_padding or not zero_gradient_padding
    ):
        raise ValueError("native revision course requires zero-gradient padding")
    if not windows:
        return ()
    local_microbatches: list[tuple[CIDRolloutWindow, ...]] = []
    portable_bucket_microbatches: list[list[tuple[CIDRolloutWindow, ...]]] = []
    resume_repair_microbatches: list[tuple[CIDRolloutWindow, ...]] = []
    buckets: dict[tuple[int, float, bool, bool, bool], list[CIDRolloutWindow]] = {}
    for window in windows:
        key = (len(window.source_steps), window.loss_weight, window.is_language_sft,
                   window.native_revision_course, window.native_need_route)
        buckets.setdefault(key, []).append(window)
    indexed_keys = list(enumerate(sorted(buckets)))
    for bucket_index, key in indexed_keys:
        length, loss_weight, _language_only, _native_revision, _need_route = key
        bucket = buckets[key]
        if shuffle:
            random.Random(seed + epoch * 1009 + length * 100_003 + bucket_index).shuffle(bucket)
        if portable_bucket_order and length_aware and len(bucket) > 1:
            # Keep a canonical order independent of world size. v4 used one global
            # shortest-to-longest ordering, which made sequence geometry drift over the
            # epoch. v5 instead shuffles fixed-size length bands (and their contents):
            # nearby examples still collate efficiently, but short/long bands are spread
            # throughout training. The fixed band size intentionally does not depend on
            # world size or micro-batch geometry so per-bucket resume cursors stay portable.
            bucket.sort(key=_rollout_window_length_key)
            if balanced_bucket_order:
                bands = [
                    bucket[start : start + _PORTABLE_LENGTH_BAND_SIZE]
                    for start in range(0, len(bucket), _PORTABLE_LENGTH_BAND_SIZE)
                ]
                band_rng = random.Random(
                    seed + epoch * 1_000_081 + length * 100_019 + bucket_index * 4_099
                )
                for band_index, band in enumerate(bands):
                    random.Random(
                        seed
                        + epoch * 1_000_099
                        + length * 100_043
                        + bucket_index * 4_123
                        + band_index
                    ).shuffle(band)
                band_rng.shuffle(bands)
                bucket = [window for band in bands for window in band]
        portable_key = _stage_b_rollout_bucket_key(bucket[0])
        consumed = int((consumed_windows_by_bucket or {}).get(portable_key, 0))
        if consumed < 0 or consumed > len(bucket):
            raise ValueError("invalid Stage B consumed bucket cursor")
        if consumed:
            bucket = bucket[consumed:]
        if not bucket:
            continue
        padding = (-len(bucket)) % world_size
        if padding:
            original = tuple(bucket)
            if legacy_resume_padding:
                # Older Stage-A checkpoints were produced with ``bucket[:padding]``.
                # For buckets smaller than the requested padding that under-filled
                # the global shard, so some ranks finished the epoch early.  Keep
                # the old shuffled prefix intact for an in-flight checkpoint and
                # append only the missing duplicate windows after the legacy
                # micro-batch shuffle below.
                bucket.extend(original[:padding])
            elif not zero_gradient_padding:
                bucket.extend(original[index % len(original)] for index in range(padding))
            else:
                bucket.extend(
                    replace(original[index % len(original)], is_padding=True)
                    for index in range(padding)
                )
        if length_aware and len(bucket) > 1 and not portable_bucket_order:
            # Keep each rank-local logical microbatch close in sequence geometry.
            # Global super-batches are shuffled as units, so sample order remains
            # stochastic without letting one long trajectory pad many short ones.
            global_microbatch = world_size * micro_batch_size
            bucket.sort(key=_rollout_window_length_key)
            groups = [
                bucket[start : start + global_microbatch]
                for start in range(0, len(bucket), global_microbatch)
            ]
            if shuffle:
                for group_index, group in enumerate(groups):
                    random.Random(
                        seed + epoch * 1_000_033 + bucket_index * 10_007 + group_index
                    ).shuffle(group)
                random.Random(seed + epoch * 1_000_037 + bucket_index * 101).shuffle(groups)
            bucket = [window for group in groups for window in group]
        local_bucket = bucket[rank::world_size]
        if legacy_resume_padding:
            target_local_windows = math.ceil(len(original) / world_size)
            missing_local_windows = target_local_windows - len(local_bucket)
            if missing_local_windows > 0:
                repairs = tuple(
                    original[index % len(original)] for index in range(missing_local_windows)
                )
                for start in range(0, len(repairs), micro_batch_size):
                    resume_repair_microbatches.append(repairs[start : start + micro_batch_size])
        bucket_microbatches = [
            tuple(local_bucket[start : start + micro_batch_size])
            for start in range(0, len(local_bucket), micro_batch_size)
        ]
        if portable_bucket_order:
            portable_bucket_microbatches.append(bucket_microbatches)
        else:
            local_microbatches.extend(bucket_microbatches)
    if portable_bucket_order:
        if shuffle:
            rng = random.Random(seed + epoch * 1_000_003 + 97)
            positions = [0] * len(portable_bucket_microbatches)
            if balanced_bucket_order:
                # A shuffled multiset of bucket ids is equivalent to sampling a bucket
                # in proportion to its remaining microbatch count at every draw. This
                # preserves the intended epoch-wide mixture instead of giving a tiny
                # bucket the same probability as a huge one and exhausting it early.
                bucket_schedule = [
                    bucket_index
                    for bucket_index, batches in enumerate(portable_bucket_microbatches)
                    for _ in batches
                ]
                rng.shuffle(bucket_schedule)
                for bucket_index in bucket_schedule:
                    position = positions[bucket_index]
                    batches = portable_bucket_microbatches[bucket_index]
                    local_microbatches.append(batches[position])
                    positions[bucket_index] = position + 1
            else:
                # v4 compatibility: select uniformly among non-empty buckets while
                # preserving each bucket's canonical prefix for mid-epoch resume.
                active = [
                    index
                    for index, batches in enumerate(portable_bucket_microbatches)
                    if batches
                ]
                previous_bucket: int | None = None
                while active:
                    candidate_positions = [
                        position
                        for position, bucket_index in enumerate(active)
                        if bucket_index != previous_bucket
                    ]
                    active_index = rng.choice(candidate_positions or list(range(len(active))))
                    bucket_index = active[active_index]
                    position = positions[bucket_index]
                    batches = portable_bucket_microbatches[bucket_index]
                    local_microbatches.append(batches[position])
                    positions[bucket_index] = position + 1
                    previous_bucket = bucket_index
                    if positions[bucket_index] == len(batches):
                        active.pop(active_index)
        else:
            local_microbatches.extend(
                microbatch for batches in portable_bucket_microbatches for microbatch in batches
            )
    elif shuffle:
        random.Random(seed + epoch * 1_000_003 + 97).shuffle(local_microbatches)
    if resume_repair_microbatches:
        local_microbatches.extend(resume_repair_microbatches)
    return tuple(window for microbatch in local_microbatches for window in microbatch)


class _StageAManualDataParallel(torch.nn.Module):
    def __init__(self, adapter: ILLaDACIDAdapter, *, frozen_backbone_sharded: bool) -> None:
        super().__init__()
        self.module = adapter
        self._cid_stage_a_ddp = True
        self._cid_stage_a_manual_data_parallel = True
        self._cid_frozen_backbone_sharded = frozen_backbone_sharded

    def no_sync(self):
        return nullcontext()

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def wrap_stage_a_frozen_shard(
    adapter: ILLaDACIDAdapter,
    *,
    device_id: int | torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
    aggressive_prefetch: bool = True,
) -> torch.nn.Module:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("Stage A frozen-backbone sharding requires distributed training")
    from cid.model.native_engine import native_engine

    engine = native_engine(capability="shard_frozen_transformer")
    if engine is None:
        raise RuntimeError("Stage A frozen-backbone sharding requires cid-engine support")

    decoder = adapter.hidden_backbone()
    layers = getattr(decoder, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("Stage A frozen-backbone sharding requires transformer layers")
    if any(parameter.requires_grad for parameter in decoder.parameters()):
        raise ValueError("Stage A frozen-backbone sharding requires a frozen decoder")

    ignored_modules = []
    input_embeddings = adapter.input_embeddings
    if any(module is input_embeddings for module in decoder.modules()):
        ignored_modules.append(input_embeddings)

    sharded_decoder = engine.shard_frozen_transformer(
        decoder,
        transformer_layer_cls=type(layers[0]),
        device_id=device_id,
        ignored_modules=tuple(ignored_modules),
        compute_dtype=compute_dtype,
        aggressive_prefetch=aggressive_prefetch,
    )
    adapter.replace_hidden_backbone(sharded_decoder)

    for parameter in adapter.parameters():
        if parameter.requires_grad:
            torch.distributed.broadcast(parameter.data, src=0)
    return _StageAManualDataParallel(adapter, frozen_backbone_sharded=True)


def wrap_stage_a_ddp(
    adapter: ILLaDACIDAdapter,
    *,
    device_ids: list[int] | None,
) -> torch.nn.Module:
    from torch.nn.parallel import DistributedDataParallel

    ignored_state = tuple(
        name for name, parameter in adapter.named_parameters() if not parameter.requires_grad
    ) + tuple(name for name, _ in adapter.backbone.named_buffers(prefix="backbone"))
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
        adapter,
        ignored_state,
    )
    kwargs: dict[str, object] = {
        "device_ids": device_ids,
        "find_unused_parameters": False,
        "gradient_as_bucket_view": True,
        "bucket_cap_mb": 128,
    }
    if "forward_sync_buffers" in signature(DistributedDataParallel).parameters:
        kwargs["forward_sync_buffers"] = False
    else:
        kwargs["broadcast_buffers"] = False
    ddp = DistributedDataParallel(adapter, **kwargs)
    # CIDTrainer uses this marker to suppress redundant gradient reductions during
    # Stage A accumulation. FSDP/Stage B intentionally keep their existing behavior.
    ddp._cid_stage_a_ddp = True
    return ddp


def stage_a_gradient_accumulation_steps(
    *,
    world_size: int,
    micro_batch_size: int,
    target_global_batch_size: int | None = None,
    explicit_steps: int | None = None,
) -> int:
    """Resolve Stage A accumulation while keeping clean elastic resumes batch-stable."""

    if world_size <= 0 or micro_batch_size <= 0:
        raise ValueError("Stage A batch dimensions must be positive")
    if explicit_steps is not None:
        if explicit_steps <= 0:
            raise ValueError("explicit Stage A gradient accumulation must be positive")
        return explicit_steps
    if target_global_batch_size is None:
        return 8
    if target_global_batch_size <= 0:
        raise ValueError("Stage A target global batch size must be positive")
    data_parallel_micro_batch = world_size * micro_batch_size
    return max(
        1,
        math.floor(target_global_batch_size / data_parallel_micro_batch + 0.5),
    )


def stage_b_gradient_accumulation_steps(
    *,
    world_size: int,
    micro_batch_size: int,
    target_global_batch_size: int,
    explicit_steps: int | None = None,
) -> int:
    """Resolve accumulation to the closest realizable transition batch."""

    if world_size <= 0 or micro_batch_size <= 0 or target_global_batch_size <= 0:
        raise ValueError("Stage B batch dimensions must be positive")
    if explicit_steps is not None:
        if explicit_steps <= 0:
            raise ValueError("explicit Stage B gradient accumulation must be positive")
        return explicit_steps
    data_parallel_micro_batch = world_size * micro_batch_size
    return max(
        1,
        math.floor(target_global_batch_size / data_parallel_micro_batch + 0.5),
    )


def stage_b_optimizer_steps_per_epoch(
    windows: tuple[CIDRolloutWindow, ...],
    *,
    world_size: int,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    seed: int = 0,
    epoch: int = 1,
    shuffle: bool = True,
    length_aware: bool = True,
    portable_bucket_order: bool = False,
    balanced_bucket_order: bool = False,
) -> int:
    """Simulate the exact globally valid-example Stage B accumulation schedule."""

    if world_size <= 0 or micro_batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise ValueError("Stage B optimizer-step dimensions must be positive")
    if epoch <= 0:
        raise ValueError("Stage B optimizer-step epoch must be positive")
    if not windows:
        return 0

    def microbatches(
        local_windows: tuple[CIDRolloutWindow, ...],
    ) -> tuple[tuple[CIDRolloutWindow, ...], ...]:
        batches: list[tuple[CIDRolloutWindow, ...]] = []
        current: list[CIDRolloutWindow] = []
        current_key: tuple[int, float, bool, bool, bool] | None = None
        for window in local_windows:
            key = (len(window.source_steps), window.loss_weight, window.is_language_sft,
                   window.native_revision_course, window.native_need_route)
            if current and (key != current_key or len(current) >= micro_batch_size):
                batches.append(tuple(current))
                current = []
            current.append(window)
            current_key = key
        if current:
            batches.append(tuple(current))
        return tuple(batches)

    rank_batches = tuple(
        microbatches(
            shard_rollout_windows(
                windows,
                world_size=world_size,
                rank=rank,
                seed=seed,
                epoch=epoch,
                shuffle=shuffle,
                micro_batch_size=micro_batch_size,
                length_aware=length_aware,
                portable_bucket_order=portable_bucket_order,
                balanced_bucket_order=balanced_bucket_order,
            )
        )
        for rank in range(world_size)
    )
    batch_counts = {len(batches) for batches in rank_batches}
    if len(batch_counts) != 1:
        raise RuntimeError("Stage B shards produced different backward schedules across ranks")

    target_global_examples = world_size * micro_batch_size * gradient_accumulation_steps
    pending_global_examples = 0
    optimizer_steps = 0
    for batch_index in range(next(iter(batch_counts))):
        aligned = tuple(batches[batch_index] for batches in rank_batches)
        lengths = {len(batch[0].source_steps) for batch in aligned if batch}
        if len(lengths) != 1:
            raise RuntimeError("Stage B shards disagree on rollout length at a backward step")
        rollout_length = next(iter(lengths))
        for _ in range(rollout_length):
            global_valid = sum(sum(not window.is_padding for window in batch) for batch in aligned)
            if global_valid == 0:
                continue
            pending_global_examples += global_valid
            if pending_global_examples >= target_global_examples:
                optimizer_steps += 1
                pending_global_examples = 0
    if pending_global_examples:
        optimizer_steps += 1
    return optimizer_steps


_CID_ADAMW_NO_DECAY_PARAMETER_NAMES = frozenset(
    {
        "need_display_query_scale",
        "need_display_query_bias",
    }
)


def _adamw_uses_weight_decay(name: str, parameter: torch.nn.Parameter) -> bool:
    """Return whether an AdamW parameter should receive decoupled weight decay."""
    if parameter.ndim < 2:
        return False
    return name.rsplit(".", 1)[-1] not in _CID_ADAMW_NO_DECAY_PARAMETER_NAMES


def _optimizer_parameter_names(
    optimizer: torch.optim.Optimizer,
    named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
) -> tuple[tuple[str, ...], ...]:
    name_by_id = {id(parameter): name for name, parameter in named_parameters}
    groups: list[tuple[str, ...]] = []
    for group in optimizer.param_groups:
        try:
            groups.append(tuple(name_by_id[id(parameter)] for parameter in group["params"]))
        except KeyError as exc:
            raise ValueError("optimizer contains a parameter outside the supplied model") from exc
    return tuple(groups)


def _legacy_stage_a_optimizer_parameter_names(
    optimizer_state: Mapping[str, Any],
    named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
) -> tuple[tuple[str, ...], ...] | None:
    """Infer pre-no-decay-fix Stage A group membership from the historical ndim rule."""
    buckets: dict[str, list[str]] = {"cid-decay": [], "cid-no-decay": []}
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        key = "cid-decay" if parameter.ndim >= 2 else "cid-no-decay"
        buckets[key].append(name)

    inferred: list[tuple[str, ...]] = []
    for group in optimizer_state.get("param_groups", ()):
        group_name = str(group.get("group_name", ""))
        if group_name not in buckets:
            return None
        names = tuple(buckets[group_name])
        if len(names) != len(group.get("params", ())):
            return None
        inferred.append(names)
    return tuple(inferred)


def load_optimizer_state_by_parameter_name(
    optimizer: torch.optim.Optimizer,
    optimizer_state: Mapping[str, Any],
    named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
    *,
    saved_parameter_names: tuple[tuple[str, ...], ...] | None = None,
) -> None:
    """Load optimizer state across parameter-group membership changes without losing moments."""
    saved_groups = tuple(optimizer_state.get("param_groups", ()))
    if saved_parameter_names is None:
        saved_parameter_names = _legacy_stage_a_optimizer_parameter_names(
            optimizer_state, named_parameters
        )
    if saved_parameter_names is None or len(saved_parameter_names) != len(saved_groups):
        optimizer.load_state_dict(dict(optimizer_state))
        return

    saved_state_by_name: dict[str, Any] = {}
    for group, names in zip(saved_groups, saved_parameter_names, strict=True):
        saved_ids = tuple(group.get("params", ()))
        if len(saved_ids) != len(names):
            optimizer.load_state_dict(dict(optimizer_state))
            return
        for saved_id, name in zip(saved_ids, names, strict=True):
            state = optimizer_state.get("state", {}).get(saved_id)
            if state is not None:
                saved_state_by_name[name] = state

    current_names = _optimizer_parameter_names(optimizer, named_parameters)
    template = optimizer.state_dict()
    template_groups = tuple(template["param_groups"])
    if len(current_names) != len(template_groups):
        raise ValueError("optimizer parameter-name layout does not match its state dict")

    saved_group_by_name = {
        str(group.get("group_name", index)): group
        for index, group in enumerate(saved_groups)
    }
    migrated_state: dict[Any, Any] = {}
    migrated_groups: list[dict[str, Any]] = []
    for index, (actual_group, template_group, names) in enumerate(
        zip(optimizer.param_groups, template_groups, current_names, strict=True)
    ):
        group_name = str(actual_group.get("group_name", index))
        saved_group = saved_group_by_name.get(group_name)
        if saved_group is None:
            optimizer.load_state_dict(dict(optimizer_state))
            return
        current_ids = tuple(template_group["params"])
        if len(current_ids) != len(names):
            raise ValueError("optimizer parameter-name layout changed during migration")
        for current_id, name in zip(current_ids, names, strict=True):
            state = saved_state_by_name.get(name)
            if state is not None:
                migrated_state[current_id] = state

        migrated_group = dict(saved_group)
        migrated_group["params"] = list(current_ids)
        migrated_group["weight_decay"] = float(actual_group.get("weight_decay", 0.0))
        migrated_group["group_name"] = group_name
        if "lr_scale" in actual_group:
            migrated_group["lr_scale"] = actual_group["lr_scale"]
        migrated_groups.append(migrated_group)

    optimizer.load_state_dict(
        {
            "state": migrated_state,
            "param_groups": migrated_groups,
        }
    )


def stage_a_adamw_parameter_groups(
    adapter: ILLaDACIDAdapter,
    *,
    weight_decay: float = 0.01,
) -> list[dict[str, object]]:
    """Build Stage A AdamW groups without decaying biases or one-dimensional controls."""
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight_decay must be finite and non-negative")
    buckets: dict[bool, list[torch.nn.Parameter]] = {True: [], False: []}
    for name, parameter in adapter.named_parameters():
        if parameter.requires_grad:
            buckets[_adamw_uses_weight_decay(name, parameter)].append(parameter)
    groups: list[dict[str, object]] = []
    for use_decay in (True, False):
        parameters = buckets[use_decay]
        if not parameters:
            continue
        groups.append(
            {
                "params": parameters,
                "weight_decay": weight_decay if use_decay else 0.0,
                "group_name": "cid-decay" if use_decay else "cid-no-decay",
            }
        )
    if not groups:
        raise ValueError("Stage A AdamW requires trainable parameters")
    return groups


def stage_b_adamw_parameter_groups(
    adapter: ILLaDACIDAdapter,
    *,
    backbone_lr_scale: float = 0.5,
    embedding_lr_scale: float | None = None,
    weight_decay: float = 0.01,
) -> list[dict[str, object]]:
    """Build stable AdamW groups for Stage B before FSDP wrapping.

    ``use_orig_params=True`` keeps these original ``nn.Parameter`` objects valid after
    wrapping. Matrix/tensor weights receive AdamW decay while one-dimensional norm
    weights and biases do not. The already-trained CID modules keep the base learning
    rate; the pretrained diffusion backbone uses a conservative multiplier to reduce
    catastrophic forgetting during the one-epoch joint continuation.
    """

    if not math.isfinite(backbone_lr_scale) or backbone_lr_scale <= 0.0:
        raise ValueError("backbone_lr_scale must be finite and positive")
    if embedding_lr_scale is not None and (
        not math.isfinite(embedding_lr_scale) or embedding_lr_scale <= 0.0
    ):
        raise ValueError("embedding_lr_scale must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight_decay must be finite and non-negative")

    split_embeddings = embedding_lr_scale is not None
    embedding_parameter_ids: set[int] = set()
    if split_embeddings:
        for module in (adapter.input_embeddings, adapter.output_embeddings):
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.nn.Parameter):
                embedding_parameter_ids.add(id(weight))

    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    for name, parameter in adapter.named_parameters():
        if not parameter.requires_grad:
            continue
        if split_embeddings and id(parameter) in embedding_parameter_ids:
            family = "embedding"
        elif name.startswith("backbone."):
            family = "backbone"
        else:
            family = "cid"
        use_decay = _adamw_uses_weight_decay(name, parameter)
        buckets.setdefault((family, use_decay), []).append(parameter)

    groups: list[dict[str, object]] = []
    families = ("backbone", "embedding", "cid") if split_embeddings else ("backbone", "cid")
    for family in families:
        for use_decay in (True, False):
            parameters = buckets.get((family, use_decay), [])
            if not parameters:
                continue
            lr_scale = (
                float(embedding_lr_scale)
                if family == "embedding"
                else backbone_lr_scale
                if family == "backbone"
                else 1.0
            )
            groups.append(
                {
                    "params": parameters,
                    "weight_decay": weight_decay if use_decay else 0.0,
                    "lr_scale": lr_scale,
                    "group_name": f"{family}-{'decay' if use_decay else 'no-decay'}",
                }
            )
    if not groups:
        raise ValueError("Stage B AdamW requires trainable parameters")
    return groups


def wrap_stage_b_fsdp(
    adapter: ILLaDACIDAdapter,
    *,
    device_id: int | torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
    cpu_offload: bool = False,
    throughput_optimized: bool = False,
    no_sync_accumulation: bool = False,
    aggressive_prefetch: bool = False,
) -> torch.nn.Module:
    from torch.distributed.fsdp import (
        BackwardPrefetch,
        CPUOffload,
        FullyShardedDataParallel,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    decoder = adapter.hidden_backbone()
    layers = getattr(decoder, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("diffusion backbone must expose non-empty layers for FSDP auto-wrap")
    layer_class = type(layers[0])
    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={layer_class},
    )
    throughput_prefetch = throughput_optimized or aggressive_prefetch
    fsdp = FullyShardedDataParallel(
        adapter,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(
            param_dtype=compute_dtype,
            reduce_dtype=compute_dtype,
            buffer_dtype=compute_dtype,
        ),
        device_id=device_id,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False,
        backward_prefetch=(
            BackwardPrefetch.BACKWARD_PRE
            if throughput_prefetch
            else BackwardPrefetch.BACKWARD_POST
        ),
        forward_prefetch=throughput_prefetch,
        limit_all_gathers=not aggressive_prefetch,
        use_orig_params=True,
    )
    # FSDP CPU offload overwrites an existing reduced CPU gradient on the next
    # backward. CIDTrainer detects this marker and explicitly accumulates those
    # already-reduced shards between micro-batches.
    fsdp._cid_cpu_offload_reduced_gradients = cpu_offload
    fsdp._cid_fsdp_no_sync_accumulation = no_sync_accumulation
    fsdp._cid_fsdp_aggressive_prefetch = aggressive_prefetch
    return fsdp


def _ensure_stage_b_npu_sharded_tensor_compatibility() -> None:
    """Patch the PyTorch 2.1 ShardedTensor device fallback on Ascend-only ranks."""

    npu = getattr(torch, "npu", None)
    torch_version = str(torch.__version__).split("+", 1)[0]
    if (
        npu is None
        or not npu.is_available()
        or torch.cuda.is_available()
        or not torch_version.startswith("2.1.")
    ):
        return
    try:
        from torch.distributed._shard.sharded_tensor.api import _SHARDED_OPS, ShardedTensor
    except ImportError:
        return

    key = torch.Tensor.device.__get__
    current = _SHARDED_OPS.get(key)
    if getattr(current, "_cid_npu_compatible", False):
        return

    def npu_tensor_device(types, args=(), kwargs=None, pg=None):
        del types, kwargs
        sharded = args[0]
        if not isinstance(sharded, ShardedTensor):
            raise TypeError("input needs to be a ShardedTensor")
        if sharded._local_shards:
            return sharded._local_shards[0].tensor.device
        if pg and pg._get_backend_name() == "gloo":
            return torch.device("cpu")
        return torch.device("npu", npu.current_device())

    npu_tensor_device._cid_npu_compatible = True
    _SHARDED_OPS[key] = npu_tensor_device


def _stage_b_dcp_save(state: Mapping[str, Any], destination: Path) -> None:
    import torch.distributed.checkpoint as dcp

    if hasattr(dcp, "save"):
        dcp.save(state, checkpoint_id=destination)
    else:
        dcp.save_state_dict(
            state,
            storage_writer=dcp.FileSystemWriter(destination),
        )


def _stage_b_dcp_load(state: Mapping[str, Any], source: Path) -> None:
    import torch.distributed.checkpoint as dcp

    if hasattr(dcp, "load"):
        dcp.load(state, checkpoint_id=source)
    else:
        dcp.load_state_dict(
            state,
            storage_reader=dcp.FileSystemReader(source),
        )


def _stage_b_dcp_load_optimizer_state(
    model_state: Mapping[str, Any],
    source: Path,
) -> Mapping[str, Any]:
    import torch.distributed.checkpoint as dcp
    import torch.distributed.checkpoint.optimizer as dcp_optimizer

    loader = getattr(dcp_optimizer, "load_sharded_optimizer_state_dict", None)
    if loader is None:
        loader = dcp.load_sharded_optimizer_state_dict
    return loader(
        model_state,
        optimizer_key="optimizer",
        storage_reader=dcp.FileSystemReader(source),
    )["optimizer"]


def _stage_b_use_rank_local_optimizer_checkpoint() -> bool:
    """Use the stable same-world-size optimizer format on the Ascend PyTorch 2.1 stack."""

    npu = getattr(torch, "npu", None)
    return (
        npu is not None
        and npu.is_available()
        and not torch.cuda.is_available()
        and str(torch.__version__).split("+", 1)[0].startswith("2.1.")
    )


def _stage_b_move_state_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _stage_b_move_state_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stage_b_move_state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_stage_b_move_state_to_cpu(item) for item in value)
    return value


def _stage_b_save_rank_local_optimizer_state(
    optimizer: torch.optim.Optimizer,
    path: Path,
) -> None:
    """Persist one optimizer shard with bounded host-memory residency."""

    state = _stage_b_move_state_to_cpu(optimizer.state_dict())
    try:
        with path.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        del state
        gc.collect()


def _stage_b_sharded_state_dict_context(model: torch.nn.Module) -> Any:
    _ensure_stage_b_npu_sharded_tensor_compatibility()
    from torch.distributed.fsdp import (
        FullyShardedDataParallel,
        ShardedOptimStateDictConfig,
        ShardedStateDictConfig,
        StateDictType,
    )

    # PyTorch 2.5's distributed-checkpoint get_state_dict() path fails when an
    # unflattened FSDP parameter has no local shard on a rank. The underlying
    # FSDP sharded state-dict path handles those zero-local-shard tensors and
    # remains compatible with Distributed Checkpoint storage.
    return FullyShardedDataParallel.state_dict_type(
        model,
        StateDictType.SHARDED_STATE_DICT,
        ShardedStateDictConfig(offload_to_cpu=True),
        ShardedOptimStateDictConfig(offload_to_cpu=True),
    )


def save_stage_b_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    trainer: CIDTrainer,
    path: str | Path,
    *,
    dataset_sha256: str | None = None,
    epoch_progress: Mapping[str, Any] | None = None,
) -> None:
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel

    if not dist.is_initialized():
        raise RuntimeError("Stage B checkpointing requires an initialized process group")
    destination = Path(path)
    if dist.get_rank() == 0:
        destination.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    semantic_snapshot = None
    if dist.get_rank() == 0:
        semantic_snapshot = _trainer_frozen_semantic_snapshot(trainer)
        if semantic_snapshot is None:
            raise ValueError(
                "Stage B checkpointing requires the independent frozen semantic encoder snapshot"
            )
        snapshot_path = destination / STAGE_B_SEMANTIC_SNAPSHOT_FILENAME
        temporary_snapshot = snapshot_path.with_name(f".{snapshot_path.name}.tmp")
        torch.save(semantic_snapshot, temporary_snapshot)
        temporary_snapshot.replace(snapshot_path)
    dist.barrier()

    rank_local_optimizer = _stage_b_use_rank_local_optimizer_checkpoint()
    with _stage_b_sharded_state_dict_context(model):
        model_state = model.state_dict()
        optimizer_state = (
            None
            if rank_local_optimizer
            else FullyShardedDataParallel.optim_state_dict(model, optimizer)
        )
    distributed_state = {"model": model_state}
    if optimizer_state is not None:
        distributed_state["optimizer"] = optimizer_state
    _stage_b_dcp_save(distributed_state, destination / "distributed")

    if rank_local_optimizer:
        # PyTorch 2.1 + torch_npu cannot reliably round-trip the sharded optimizer
        # through DCP. Materialize one rank at a time to stay within shared host memory.
        del distributed_state
        del model_state
        gc.collect()
        for checkpoint_rank in range(dist.get_world_size()):
            dist.barrier()
            if dist.get_rank() == checkpoint_rank:
                _stage_b_save_rank_local_optimizer_state(
                    optimizer,
                    destination / f"optimizer-rank-{dist.get_rank():04d}.pt",
                )
            dist.barrier()

    torch.save(
        trainer.local_progress_state(),
        destination / f"rank-{dist.get_rank():04d}.pt",
    )
    if dist.get_rank() == 0:
        assert semantic_snapshot is not None
        metadata = {
            "format_version": 6,
            "neural_contract_version": CID_NEURAL_CONTRACT_VERSION,
            "supervision_contract_version": CID_SUPERVISION_CONTRACT_VERSION,
            "kind": "cid-stage-b-fsdp",
            "model_state_layout": "fsdp-sharded-dcp",
            "optimizer_state_layout": (
                "rank-local" if rank_local_optimizer else "fsdp-sharded-dcp"
            ),
            "world_size": dist.get_world_size(),
            "dataset_sha256": dataset_sha256,
            "tokenizer_identity": tokenizer_source_identity(trainer.tensorizer.tokenizer),
            "semantic_pooling": getattr(trainer.config, "semantic_pooling", "mean-v1"),
            "semantic_embedding_snapshot": _semantic_snapshot_metadata(semantic_snapshot),
            "adapter_config": asdict(trainer.adapter.config),
            "backbone": {
                "model_type": str(trainer.adapter.backbone.config.model_type),
                "hidden_size": trainer.adapter.d_model,
                "vocab_size": trainer.adapter.vocab_size,
                "mask_token_id": trainer.adapter.mask_token_id,
                "identity": getattr(trainer.adapter, "_cid_backbone_identity", None),
            },
        }
        if epoch_progress is not None:
            metadata["epoch_progress"] = dict(epoch_progress)
        (destination / "metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    dist.barrier()


def initialize_stage_b_from_fsdp_shards(
    model: torch.nn.Module,
    adapter: ILLaDACIDAdapter,
    path: str | Path,
) -> dict[str, Any]:
    """Load only local FSDP weights for a fresh optimizer, not a training resume.

    The adapter was initialized from the base model before wrapping.  Loading
    its local shards avoids reading a complete CPU model on every rank.
    """
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("Stage B shard initialization requires an initialized process group")
    source = Path(path)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("kind") != "cid-stage-b-fsdp":
        raise ValueError("initialization requires a Stage B FSDP checkpoint")
    if metadata.get("neural_contract_version") != CID_NEURAL_CONTRACT_VERSION:
        raise ValueError("Stage B checkpoint neural contract is incompatible")
    if not _adapter_config_matches(metadata["adapter_config"], adapter.config):
        raise ValueError("Stage B checkpoint adapter configuration does not match")
    if metadata.get("model_state_layout") != "fsdp-sharded-dcp":
        raise ValueError("initialization requires FSDP-sharded model state")
    with _stage_b_sharded_state_dict_context(model):
        model_state = model.state_dict()
        state = {"model": model_state}
        _stage_b_dcp_load(state, source / "distributed")
        model.load_state_dict(state["model"])
    return metadata


def load_stage_b_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    trainer: CIDTrainer,
    path: str | Path,
    *,
    expected_dataset_sha256: str | None = None,
) -> dict[str, Any]:
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel

    if not dist.is_initialized():
        raise RuntimeError("Stage B checkpointing requires an initialized process group")
    source = Path(path)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    version = int(metadata.get("format_version", 0))
    if version not in (4, 5, 6) or metadata.get("kind") != "cid-stage-b-fsdp":
        raise ValueError("unsupported Stage B checkpoint format")
    if metadata.get("neural_contract_version") != CID_NEURAL_CONTRACT_VERSION:
        raise ValueError("Stage B checkpoint neural contract is incompatible")
    if metadata.get("supervision_contract_version") != CID_SUPERVISION_CONTRACT_VERSION:
        raise ValueError(
            "Stage B resume requires a checkpoint with current Need/Display "
            "supervision; old optimizer states must not be mixed with corrected training"
        )
    if metadata.get("model_state_layout") != "fsdp-sharded-dcp":
        raise ValueError("unsupported Stage B checkpoint state layout")
    saved_world_size = int(metadata["world_size"])
    current_world_size = dist.get_world_size()
    optimizer_layout = metadata.get("optimizer_state_layout")
    if version == 4 and optimizer_layout != "rank-local":
        raise ValueError("unsupported Stage B checkpoint state layout")
    if version == 5 and optimizer_layout != "fsdp-sharded-dcp":
        raise ValueError("unsupported Stage B checkpoint state layout")
    if version == 6 and optimizer_layout not in {"rank-local", "fsdp-sharded-dcp"}:
        raise ValueError("unsupported Stage B checkpoint state layout")
    if optimizer_layout == "rank-local" and saved_world_size != current_world_size:
        raise ValueError("Stage B rank-local resume requires the original world size")
    if version == 6 and not isinstance(metadata.get("semantic_embedding_snapshot"), Mapping):
        raise ValueError("Stage B checkpoint is missing its frozen semantic embedding snapshot")
    if (
        expected_dataset_sha256 is not None
        and metadata.get("dataset_sha256") != expected_dataset_sha256
    ):
        raise ValueError("Stage B checkpoint dataset SHA-256 does not match training data")
    if not _adapter_config_matches(metadata["adapter_config"], trainer.adapter.config):
        raise ValueError("Stage B checkpoint adapter configuration does not match")
    backbone = metadata["backbone"]
    if (
        int(backbone["hidden_size"]) != trainer.adapter.d_model
        or int(backbone["vocab_size"]) != trainer.adapter.vocab_size
        or str(backbone["model_type"]) != str(trainer.adapter.backbone.config.model_type)
        or int(backbone.get("mask_token_id", trainer.adapter.mask_token_id))
        != trainer.adapter.mask_token_id
        or not backbone_identity_matches(
            trainer.adapter,
            backbone.get("identity"),
        )
    ):
        raise ValueError("Stage B checkpoint backbone geometry does not match")
    _validate_tokenizer_identity(
        metadata.get("tokenizer_identity"),
        trainer.tensorizer.tokenizer,
    )

    with _stage_b_sharded_state_dict_context(model):
        model_state = model.state_dict()
    distributed_state = {"model": model_state}
    _stage_b_dcp_load(distributed_state, source / "distributed")
    with _stage_b_sharded_state_dict_context(model):
        model.load_state_dict(distributed_state["model"])
    if optimizer_layout == "fsdp-sharded-dcp":
        optimizer_state = _stage_b_dcp_load_optimizer_state(
            distributed_state["model"],
            source / "distributed",
        )
        flattened_optimizer_state = FullyShardedDataParallel.optim_state_dict_to_load(
            model,
            optimizer,
            optimizer_state,
        )
        optimizer.load_state_dict(flattened_optimizer_state)
    else:
        optimizer.load_state_dict(
            torch.load(
                source / f"optimizer-rank-{dist.get_rank():04d}.pt",
                map_location="cpu",
                weights_only=False,
            )
        )

    if version == 6:
        current_encoder = trainer.tensorizer.text_encoder
        restored_encoder = load_stage_b_semantic_encoder(
            trainer.adapter,
            trainer.tensorizer.tokenizer,
            source,
            device=current_encoder.device,
            embedding_device=current_encoder.embedding_device,
        )
        if restored_encoder.pooling_mode != trainer.config.semantic_pooling:
            raise ValueError(
                "Stage B frozen semantic snapshot pooling does not match trainer configuration"
            )
        trainer.tensorizer.text_encoder = restored_encoder

    if saved_world_size == current_world_size:
        local_state_path = source / f"rank-{dist.get_rank():04d}.pt"
        local_state = torch.load(local_state_path, map_location="cpu", weights_only=False)
        trainer.restore_local_progress_state(local_state)
    else:
        portable_state = torch.load(
            source / "rank-0000.pt",
            map_location="cpu",
            weights_only=False,
        )
        trainer.restore_portable_progress_state(
            portable_state,
            seed=(
                trainer.config.seed
                + dist.get_rank()
                + int(portable_state["trainer_state"]["optimizer_steps"]) * 104729
            ),
        )
    dist.barrier()
    return metadata



def initialize_stage_b_from_fsdp_checkpoint(
    adapter: ILLaDACIDAdapter,
    path: str | Path,
) -> dict[str, Any]:
    """Load only model weights from a sharded Stage B checkpoint.

    This is initialization for a new run, not optimizer/curriculum resumption.
    Every training rank reads the same complete state before FSDP sharding.
    """
    source = Path(path)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("kind") != "cid-stage-b-fsdp":
        raise ValueError("initialization requires a Stage B FSDP checkpoint")
    if metadata.get("neural_contract_version") != CID_NEURAL_CONTRACT_VERSION:
        raise ValueError("Stage B checkpoint neural contract is incompatible")
    if not _adapter_config_matches(metadata["adapter_config"], adapter.config):
        raise ValueError("Stage B checkpoint adapter configuration does not match")
    state = {"model": adapter.state_dict()}
    _stage_b_dcp_load(state, source / "distributed")
    adapter.load_state_dict(state["model"], strict=True)
    return metadata

def load_stage_b_model_checkpoint(
    model: torch.nn.Module,
    adapter: ILLaDACIDAdapter,
    path: str | Path,
    *,
    tokenizer: Any | None = None,
    semantic_device: torch.device | str | None = None,
    semantic_embedding_device: torch.device | str | None = None,
) -> ILLaDATextEncoder | None:
    """Load Stage B model shards and, for new checkpoints, their exact semantic snapshot."""

    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("Stage B model loading requires an initialized process group")
    source = Path(path)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    version = int(metadata.get("format_version", 0))
    if version not in (4, 5, 6) or metadata.get("kind") != "cid-stage-b-fsdp":
        raise ValueError("unsupported Stage B checkpoint format")
    if metadata.get("neural_contract_version") != CID_NEURAL_CONTRACT_VERSION:
        raise ValueError("Stage B checkpoint neural contract is incompatible")
    if metadata.get("model_state_layout") != "fsdp-sharded-dcp":
        raise ValueError("unsupported Stage B checkpoint model state layout")
    if not _adapter_config_matches(metadata["adapter_config"], adapter.config):
        raise ValueError("Stage B checkpoint adapter configuration does not match")
    backbone = metadata["backbone"]
    if (
        int(backbone["hidden_size"]) != adapter.d_model
        or int(backbone["vocab_size"]) != adapter.vocab_size
        or str(backbone["model_type"]) != str(adapter.backbone.config.model_type)
        or int(backbone.get("mask_token_id", adapter.mask_token_id))
        != adapter.mask_token_id
        or not backbone_identity_matches(adapter, backbone.get("identity"))
    ):
        raise ValueError("Stage B checkpoint backbone geometry does not match")
    _validate_tokenizer_identity(metadata.get("tokenizer_identity"), tokenizer)

    semantic_encoder = None
    if version == 6:
        if tokenizer is None or semantic_device is None:
            raise ValueError(
                "Stage B format-6 inference requires tokenizer and semantic_device so the "
                "saved frozen semantic snapshot cannot be silently replaced by live embeddings"
            )
        semantic_encoder = load_stage_b_semantic_encoder(
            adapter,
            tokenizer,
            source,
            device=semantic_device,
            embedding_device=semantic_embedding_device,
        )
        if semantic_encoder.pooling_mode != str(metadata.get("semantic_pooling", "")):
            raise ValueError("Stage B semantic snapshot pooling does not match checkpoint metadata")

    with _stage_b_sharded_state_dict_context(model):
        model_state = model.state_dict()
    distributed_state = {"model": model_state}
    _stage_b_dcp_load(distributed_state, source / "distributed")
    with _stage_b_sharded_state_dict_context(model):
        model.load_state_dict(distributed_state["model"])
    dist.barrier()
    return semantic_encoder
