from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

import torch

from cid.contracts import ModelContext, ModelUpdate, Percept
from cid.defaults import (
    DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
    DEFAULT_DISPLAY_REVISION_FRACTION,
    DEFAULT_DISPLAY_REVISION_MARGIN,
)
from cid.lifecycle import MODELED_LIFECYCLES
from cid.model.diffusion import (
    CIDDiffusionScheduler,
    denoising_noise_level,
    denoising_reveal_fraction,
)
from cid.model.display_revision import DisplayRevisionConfig, DisplayRevisionController
from cid.model.encoding import (
    ILLaDATextEncoder,
    canonical_fact_text,
    canonical_percept_text,
    canonical_percept_value_text,
)
from cid.model.illada import ILLADA_8B_BASE, ILLaDACIDAdapter
from cid.model.lfm_native import LFMNativeDisplayDecoder
from cid.model.loading import load_cid_tokenizer
from cid.model.materialize import CIDMaterializer, ClosedWorldMaterializationCatalog
from cid.model.tensors import CIDTensorBatch, build_percept_routing_masks, semantic_batch_as_tensor
from cid.state import CognitiveRole, FactItem

logger = logging.getLogger(__name__)


class ILLaDAContextTensorizer:
    def __init__(
        self,
        adapter: ILLaDACIDAdapter,
        tokenizer: Any,
        *,
        text_encoder: ILLaDATextEncoder | None = None,
    ) -> None:
        self.adapter = adapter
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder or ILLaDATextEncoder(adapter, tokenizer)
        self.scheduler = CIDDiffusionScheduler(
            adapter.mask_token_id, adapter.eos_token_id,
            display_initialization=adapter.config.display_initialization,
            initial_mask_tokens=adapter.config.identity_initial_mask_tokens,
            allow_pending_eos=adapter.config.backbone_protocol == "cid-answer",
        )
        if self.text_encoder.d_model != adapter.d_model:
            raise ValueError("runtime text encoder width must match the CID adapter")

    @classmethod
    def from_pretrained(
        cls,
        adapter: ILLaDACIDAdapter,
        model_name_or_path: str = ILLADA_8B_BASE,
        **tokenizer_kwargs: object,
    ) -> ILLaDAContextTensorizer:
        tokenizer = load_cid_tokenizer(model_name_or_path, **tokenizer_kwargs)
        return cls(adapter, tokenizer)

    def __call__(
        self,
        context: ModelContext,
        *,
        generator: torch.Generator | None = None,
        display_noise_level: float = 1.0,
    ) -> CIDTensorBatch:
        device = self.text_encoder.device
        dtype = self.text_encoder.dtype
        thought = context.thought
        if thought.width != self.adapter.d_model:
            raise ValueError("runtime TCT width does not match backbone hidden size")
        if (
            context.display.unresolved
            and context.display.mask_token_id != self.adapter.mask_token_id
        ):
            raise ValueError(
                f"display canvas must use backbone mask token id {self.adapter.mask_token_id}"
            )

        role_order = tuple(CognitiveRole)
        lifecycle_order = MODELED_LIFECYCLES
        thought_semantic = semantic_batch_as_tensor(
            thought.cells,
            device=device,
            dtype=dtype,
        )
        role_count = len(role_order)
        control = torch.tensor(
            [
                [
                    [
                        *(float(cell.roles.get(role, 0.0)) for role in role_order),
                        float(
                            lifecycle_order.index(cell.lifecycle)
                            if cell.occupied and cell.lifecycle in lifecycle_order
                            else 0
                        ),
                        float(cell.uncertainty),
                        float(cell.noise),
                        float(cell.occupied),
                    ]
                    for cell in thought.cells
                ]
            ],
            device=device,
            dtype=dtype,
        )
        role_features = control[..., :role_count]
        lifecycle_index = control[..., role_count].long()
        uncertainty = control[..., role_count + 1 : role_count + 2]
        local_noise = control[..., role_count + 2 : role_count + 3]
        slot_occupancy = control[..., role_count + 3 : role_count + 4]
        lifecycle_features = (
            torch.nn.functional.one_hot(
                lifecycle_index,
                num_classes=len(lifecycle_order),
            ).to(dtype=dtype)
            * slot_occupancy
        )
        thought_corruption = self.scheduler.corrupt_thought(
            thought_semantic,
            local_noise.squeeze(-1),
            slot_occupancy,
            noise_scale=self.text_encoder.semantic_noise_scale,
            generator=generator,
        )
        display_ids = torch.tensor(
            [context.display.token_ids],
            device=device,
            dtype=torch.long,
        )
        if bool(((display_ids < 0) | (display_ids >= self.adapter.vocab_size)).any()):
            raise ValueError("display canvas contains token IDs outside the backbone vocabulary")
        if not 0.0 <= display_noise_level <= 1.0:
            raise ValueError("display_noise_level must be in [0, 1]")
        display_noise = torch.full(
            (*display_ids.shape, 1), display_noise_level, device=device, dtype=dtype
        )
        # The physical tail after EOS stays latent so later diffusion steps can move EOS and
        # expand the visible answer without changing the display canvas capacity.
        display_padding_mask = torch.zeros_like(display_ids, dtype=torch.bool)
        prompt_ids = self.text_encoder.tokenize_prompt(
            context.prompt, protocol=self.adapter.config.backbone_protocol
        )

        fact_memory = self.text_encoder.encode_texts(
            tuple(self._fact_text(item) for item in context.facts.items.values()),
            detach=True,
        )
        percept_texts = tuple(self._percept_text(item) for item in context.percepts)
        if percept_texts:
            # Match training exactly: keep the token grid so exact values survive.
            percept_grid, percept_token_keys = self.text_encoder.encode_token_grid(
                percept_texts, detach=True
            )
            count, width = percept_grid.shape[1], percept_grid.shape[2]
            percept_memory = percept_grid.reshape(1, count * width, -1)
            percept_padding_mask = ~percept_token_keys.reshape(1, count * width)
        else:
            percept_memory = self.text_encoder.encode_texts((), detach=True)
            percept_padding_mask = None
        percept_thought_mask, percept_display_mask = self._percept_target_masks(
            context, device=device, tokens_per_percept=(width if percept_texts else 1)
        )
        # Also splice the observation into the backbone sequence. Values are read by
        # the backbone's self-attention, not by the parallel residual, so this is the
        # pathway that makes an observed number reproducible. Phrased as running
        # context so the surrounding language distribution stays natural.
        percept_sequence_ids = None
        percept_sequence_mask = None
        if percept_texts:
            observed = ", ".join(
                canonical_percept_value_text(item.observation.value)
                for item in context.percepts
            )
            # Stated as a plain fact rather than a field label: "Observation:" and
            # JSON payloads made the model narrate the payload ("format(record_lookup,
            # ...)") instead of answering with the value.
            segment = f" The observed value is {observed}."
            # Plain tokenisation: the chat template would wrap this fragment in
            # [Question]...[/Answer] markup and the model would learn to emit that
            # instead of an answer. encode_token_grid already batches without
            # special tokens, so every tokenizer backend takes the same path.
            seq = self.text_encoder.tokenize_segment(segment)
            if seq.shape[1]:
                percept_sequence_ids = seq.to(device=device, dtype=torch.long)
                percept_sequence_mask = torch.ones_like(percept_sequence_ids, dtype=torch.bool)
        source_memory = self.text_encoder.encode_source_descriptors(
            context.sources,
            detach=True,
        )
        return CIDTensorBatch(
            thought_semantic=thought_corruption.semantic,
            role_features=role_features,
            uncertainty=uncertainty,
            local_noise=thought_corruption.noise,
            slot_occupancy=slot_occupancy,
            prompt_ids=prompt_ids,
            display_ids=display_ids,
            display_noise=display_noise,
            fact_memory=fact_memory,
            percept_memory=percept_memory,
            percept_padding_mask=percept_padding_mask,
            source_memory=source_memory,
            lifecycle_features=lifecycle_features,
            percept_thought_mask=percept_thought_mask,
            percept_display_mask=percept_display_mask,
            display_padding_mask=display_padding_mask,
            percept_sequence_ids=percept_sequence_ids,
            percept_sequence_mask=percept_sequence_mask,
        )

    @staticmethod
    def _fact_text(item: FactItem) -> str:
        return canonical_fact_text(item)

    @staticmethod
    def _percept_text(item: Percept) -> str:
        return canonical_percept_text(
            source=item.source,
            value=item.observation.value,
            version=item.observation.version,
            anchors=item.observation.anchors,
            target_cells=item.target_cells,
            target_display=item.target_display,
        )

    @staticmethod
    def _percept_target_masks(
        context: ModelContext, *, device: torch.device, tokens_per_percept: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cell_slots = {
            cell.cell_id: slot
            for slot, cell in enumerate(context.thought.cells)
            if cell.occupied and cell.cell_id is not None
        }
        mask_thought, mask_display = build_percept_routing_masks(
            tuple(percept.target_cells for percept in context.percepts),
            tuple(percept.target_display for percept in context.percepts),
            cell_slots=cell_slots,
            thought_slots=context.thought.capacity,
            display_length=len(context.display.token_ids),
            device=device,
        )
        if tokens_per_percept <= 1:
            return mask_thought, mask_display
        return (
            mask_thought.repeat_interleave(tokens_per_percept, dim=-1),
            mask_display.repeat_interleave(tokens_per_percept, dim=-1),
        )


@dataclass(frozen=True, slots=True)
class ILLaDANeuralPolicyConfig:
    denoising_steps: int = 8
    display_revision_fraction: float = DEFAULT_DISPLAY_REVISION_FRACTION
    display_revision_margin: float = DEFAULT_DISPLAY_REVISION_MARGIN
    display_repetition_score_multiplier: float = DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER
    display_loop_repair: bool = True
    display_reveal_cap: float = 0.25
    display_max_reveals_per_step: int = 0
    display_ban_non_eos_specials: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.denoising_steps <= 0:
            raise ValueError("denoising_steps must be positive")
        if not 0.0 <= self.display_revision_fraction <= 1.0:
            raise ValueError("display_revision_fraction must be in [0, 1]")
        if self.display_revision_margin < 0.0:
            raise ValueError("display_revision_margin must be non-negative")
        if not 0.0 < self.display_repetition_score_multiplier <= 1.0:
            raise ValueError("display_repetition_score_multiplier must be in (0, 1]")
        if not 0.0 < self.display_reveal_cap <= 1.0:
            raise ValueError("display_reveal_cap must be in (0, 1]")
        if self.display_max_reveals_per_step < 0:
            raise ValueError("display_max_reveals_per_step must be non-negative")


class ILLaDANeuralPolicy:
    def __init__(
        self,
        adapter: ILLaDACIDAdapter,
        tensorizer: ILLaDAContextTensorizer,
        *,
        materializer: CIDMaterializer | None = None,
        catalog: ClosedWorldMaterializationCatalog | None = None,
        scheduler: CIDDiffusionScheduler | None = None,
        config: ILLaDANeuralPolicyConfig | None = None,
        forward_model: torch.nn.Module | None = None,
    ) -> None:
        if tensorizer.adapter is not adapter:
            raise ValueError("tensorizer and neural policy must share the same adapter")
        self.adapter = adapter
        self.tensorizer = tensorizer
        self.materializer = materializer or CIDMaterializer()
        if getattr(adapter, "identity_path", None) is not None:
            allocation = self.materializer.config
            if (
                allocation.allocation_threshold != adapter.config.identity_allocation_threshold
                or allocation.max_allocations_per_step
                != adapter.config.identity_max_allocations_per_step
            ):
                raise ValueError(
                    "identity-preserving Thought allocation parameters must match the "
                    "runtime materializer's allocation threshold and step budget"
                )
        self.catalog = catalog or ClosedWorldMaterializationCatalog()
        self.scheduler = scheduler or tensorizer.scheduler
        self.config = config or ILLaDANeuralPolicyConfig()
        self.native_decoder = (
            LFMNativeDisplayDecoder(
                tensorizer.tokenizer,
                mask_id=adapter.mask_token_id,
                eos_id=adapter.eos_token_id,
            ) if adapter.config.backbone_protocol == "lfm-native" else None
        )
        self.forward_model = forward_model or adapter
        self.generator = torch.Generator(device=self.tensorizer.text_encoder.device)
        self.generator.manual_seed(self.config.seed)
        self.semantic_rms_exceedances = 0
        self.peak_semantic_rms: float | None = None
        self.display_revision_controller = DisplayRevisionController(
            DisplayRevisionConfig(loop_repair_enabled=self.config.display_loop_repair),
            tokenizer=tensorizer.tokenizer,
        )

    def step(self, context: ModelContext) -> ModelUpdate:
        # Existing clients still provide the old one-token initial boundary.
        # Upgrade that exact empty state only for explicitly selected vNext
        # checkpoints, without silently affecting existing joint CID models.
        if (
            context.step == 0
            and self.scheduler.display_initialization == "preallocated"
            and context.display.token_ids
            == (
                self.scheduler.mask_token_id,
                self.scheduler.eos_token_id,
            )
            + (self.scheduler.mask_token_id,) * (len(context.display.token_ids) - 2)
        ):
            context = replace(
                context,
                display=self.scheduler.initial_display(len(context.display.token_ids)),
            )
        diffusion_step = context.diffusion_step
        self.display_revision_controller.observe_context(context)
        batch = self.tensorizer(
            context,
            generator=self.generator,
            display_noise_level=denoising_noise_level(diffusion_step, self.config.denoising_steps),
        )
        with torch.no_grad():
            output = self.forward_model(batch)
            exceeded_rms = self.tensorizer.text_encoder.validate_semantic_state(
                output.thought_semantic, report_rms_excess=True
            )
            if exceeded_rms is not None:
                self.semantic_rms_exceedances += 1
                self.peak_semantic_rms = max(self.peak_semantic_rms or 0.0, exceeded_rms)
                if self.semantic_rms_exceedances == 1:
                    logger.warning(
                        "CID inference semantic RMS %.6g exceeds diagnostic threshold %.6g "
                        "at diffusion step %d; continuing inference",
                        exceeded_rms,
                        self.tensorizer.text_encoder.semantic_noise_scale * 32.0,
                        diffusion_step,
                    )
            if self.native_decoder is not None:
                display_ids = self.display_revision_controller.refine_native_display(
                    self.native_decoder,
                    batch.display_ids,
                    output.display_logits,
                    revision_fraction=self.config.display_revision_fraction,
                    revision_margin=self.config.display_revision_margin,
                    repetition_score_multiplier=self.config.display_repetition_score_multiplier,
                )
                return self.materializer.materialize(
                    output,
                    context,
                    catalog=self.catalog,
                    display_token_ids=tuple(int(token) for token in display_ids[0].tolist()),
                )
            reveal = min(
                (
                    self.config.display_reveal_cap
                    if self.config.display_loop_repair
                    and context.display.realized_length
                    >= self.display_revision_controller.config.loop_min_tokens
                    else 1.0
                ),
                denoising_reveal_fraction(diffusion_step, self.config.denoising_steps),
            )
            if self.config.display_max_reveals_per_step:
                reveal = min(
                    reveal, self.config.display_max_reveals_per_step / batch.display_ids.shape[-1]
                )
            logits = output.display_logits
            if self.config.display_ban_non_eos_specials:
                tokenizer = self.tensorizer.text_encoder.tokenizer
                banned = [
                    int(x) for x in tokenizer.all_special_ids
                    if x != self.scheduler.eos_token_id and 0 <= int(x) < logits.shape[-1]
                ]
                if banned:
                    logits = logits.float().clone()
                    logits[..., banned] = -1e9
            display_ids = self.display_revision_controller.refine_display(
                self.scheduler,
                batch.display_ids,
                logits,
                reveal_fraction=reveal,
                revision_fraction=self.config.display_revision_fraction,
                revision_margin=self.config.display_revision_margin,
                repetition_score_multiplier=self.config.display_repetition_score_multiplier,
            )
        return self.materializer.materialize(
            output,
            context,
            catalog=self.catalog,
            display_token_ids=tuple(int(token) for token in display_ids[0].tolist()),
        )
