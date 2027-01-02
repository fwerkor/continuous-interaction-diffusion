from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import torch

from cid.data import TrajectoryExample
from cid.defaults import (
    DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
    DEFAULT_DISPLAY_REVISION_FRACTION,
    DEFAULT_DISPLAY_REVISION_MARGIN,
)
from cid.evaluation import (
    ReplayEvaluationResult,
    RuntimeTaskEvaluation,
    display_exact_match,
    run_replay_case,
)
from cid.grounding import ObjectKind, ObjectRef
from cid.model.encoding import ILLaDATextEncoder, stable_text
from cid.model.illada import ILLaDACIDAdapter
from cid.model.materialize import (
    AnchorCandidate,
    ArgumentCandidate,
    CIDMaterializer,
    CIDMaterializerConfig,
    ClosedWorldMaterializationCatalog,
    ObjectCandidate,
)
from cid.model.policy import (
    ILLaDAContextTensorizer,
    ILLaDANeuralPolicy,
    ILLaDANeuralPolicyConfig,
)
from cid.runtime.engine import RuntimeConfig
from cid.state import CognitiveCell, CognitiveField, DisplayCanvas


@dataclass(frozen=True, slots=True)
class NeuralBenchmarkCaseResult:
    example_id: str
    final_text: str
    final_display_ids: tuple[int, ...]
    runtime_steps: int
    evaluation: RuntimeTaskEvaluation
    strict_exact_display: bool | None
    trace_events: tuple[dict[str, Any], ...]
    semantic_rms_exceedances: int = 0
    peak_semantic_rms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "final_text": self.final_text,
            "final_display_ids": list(self.final_display_ids),
            "runtime_steps": self.runtime_steps,
            "evaluation": asdict(self.evaluation),
            "strict_exact_display": self.strict_exact_display,
            "trace_events": list(self.trace_events),
            "semantic_rms_exceedances": self.semantic_rms_exceedances,
            "peak_semantic_rms": self.peak_semantic_rms,
        }


async def run_neural_benchmark_case(
    adapter: ILLaDACIDAdapter,
    tokenizer: Any,
    example: TrajectoryExample,
    *,
    text_encoder: ILLaDATextEncoder | None = None,
    forward_model: torch.nn.Module | None = None,
    seed_teacher_state: bool = False,
    denoising_steps: int = 8,
    display_canvas_tokens: int | None = None,
    display_revision_fraction: float = DEFAULT_DISPLAY_REVISION_FRACTION,
    display_revision_margin: float = DEFAULT_DISPLAY_REVISION_MARGIN,
    display_repetition_score_multiplier: float = DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
    display_max_reveals_per_step: int = 0,
    display_ban_non_eos_specials: bool = False,
    materializer_config: CIDMaterializerConfig | None = None,
    runtime_config: RuntimeConfig | None = None,
    max_steps: int | None = None,
    seed: int = 0,
    replay_source_mode: str = "scheduled-events",
) -> NeuralBenchmarkCaseResult:
    encoder = text_encoder or ILLaDATextEncoder(adapter, tokenizer)
    tensorizer = ILLaDAContextTensorizer(
        adapter,
        tokenizer,
        text_encoder=encoder,
    )
    policy = ILLaDANeuralPolicy(
        adapter,
        tensorizer,
        materializer=CIDMaterializer(materializer_config),
        catalog=build_materialization_catalog(example, encoder),
        config=ILLaDANeuralPolicyConfig(
            denoising_steps=denoising_steps,
            display_revision_fraction=display_revision_fraction,
            display_revision_margin=display_revision_margin,
            display_repetition_score_multiplier=display_repetition_score_multiplier,
            display_max_reveals_per_step=display_max_reveals_per_step,
            display_ban_non_eos_specials=display_ban_non_eos_specials,
            seed=seed,
        ),
        forward_model=forward_model,
    )
    expected_ids_tensor = encoder.tokenize(example.target_display, add_special_tokens=False)
    expected_ids = tuple(int(token) for token in expected_ids_tensor[0].tolist())
    if not expected_ids:
        raise ValueError("benchmark target display must tokenize to at least one token")
    canvas_tokens = _benchmark_display_canvas_tokens(adapter, display_canvas_tokens)

    thought = (
        teacher_seed_thought(example, adapter, encoder)
        if seed_teacher_state
        else CognitiveField.empty(
            capacity=adapter.config.max_thought_slots,
            width=adapter.d_model,
        )
    )
    display = DisplayCanvas.initial_unresolved(
        length=canvas_tokens,
        mask_token_id=adapter.mask_token_id,
        eos_token_id=adapter.eos_token_id,
        initial_mask_tokens=adapter.config.initial_display_mask_tokens(canvas_tokens),
    )
    effective_runtime_config = runtime_config
    if max_steps is not None:
        effective_runtime_config = replace(
            runtime_config or RuntimeConfig(),
            max_steps=max_steps,
        )
    replay: ReplayEvaluationResult = await run_replay_case(
        policy,
        example,
        thought=thought,
        display=display,
        expected_display_ids=expected_ids,
        runtime_config=effective_runtime_config,
        replay_source_mode=replay_source_mode,
    )
    final_ids = tuple(int(token) for token in replay.runtime.display.visible_token_ids)
    final_text = tokenizer.decode(list(final_ids), skip_special_tokens=True)
    strict_exact_display = replay.evaluation.exact_display
    evaluation = replace(
        replay.evaluation,
        exact_display=display_exact_match(final_text, example.target_display),
    )
    return NeuralBenchmarkCaseResult(
        example_id=example.example_id,
        final_text=final_text,
        final_display_ids=final_ids,
        runtime_steps=replay.runtime.steps,
        evaluation=evaluation,
        strict_exact_display=strict_exact_display,
        trace_events=_decode_display_trace_events(replay.runtime.trace.to_dicts(), tokenizer),
        semantic_rms_exceedances=policy.semantic_rms_exceedances,
        peak_semantic_rms=policy.peak_semantic_rms,
    )


def _decode_display_trace_events(
    events: tuple[dict[str, Any], ...],
    tokenizer: Any,
) -> tuple[dict[str, Any], ...]:
    decoded: list[dict[str, Any]] = []
    token_text: dict[int, str] = {}
    for event in events:
        item = dict(event)
        payload = dict(item.get("payload", {}))
        visible_ids = payload.get("display_visible_token_ids")
        if visible_ids is not None:
            token_ids = list(visible_ids)
            payload["display_text"] = tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
            )
            payload["display_materialized_text"] = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
            )
        if "display_previous_token_ids" in payload:
            for ids_key, text_key in (
                ("display_token_ids", "display_token_text"),
                ("display_previous_token_ids", "display_previous_token_text"),
            ):
                ids = payload.get(ids_key, [])
                for token in ids:
                    if token not in token_text:
                        token_text[token] = tokenizer.decode([token], skip_special_tokens=False)
                payload[text_key] = [token_text[token] for token in ids]
        item["payload"] = payload
        decoded.append(item)
    return tuple(decoded)


def _benchmark_display_canvas_tokens(
    adapter: ILLaDACIDAdapter,
    configured_tokens: int | None,
) -> int:
    """Resolve benchmark Display capacity without consulting the ground-truth answer."""

    canvas = (
        int(adapter.config.display_canvas_tokens)
        if configured_tokens is None
        else int(configured_tokens)
    )
    if not 1 < canvas <= adapter.config.max_display_tokens:
        raise ValueError(
            "benchmark display canvas must be in [2, adapter max_display_tokens]"
        )
    return canvas


def build_materialization_catalog(
    example: TrajectoryExample,
    text_encoder: ILLaDATextEncoder,
) -> ClosedWorldMaterializationCatalog:
    arguments: list[ArgumentCandidate] = []
    seen_arguments: set[tuple[str, str, str]] = set()
    workspace_documents = tuple(
        item
        for item in example.metadata.get("benchmark_workspace_documents", ())
        if isinstance(item, dict)
    )
    has_task_local_workspace = bool(workspace_documents)

    def add_argument(source: str, name: str, value: Any) -> None:
        encoded = stable_text(value)
        key = (source, name, encoded)
        if key in seen_arguments:
            return
        seen_arguments.add(key)
        arguments.append(
            ArgumentCandidate(
                source=source,
                name=name,
                value=value,
                embedding=text_encoder.encode_one(encoded, detach=True),
            )
        )

    for binding in example.binding_targets:
        if has_task_local_workspace and binding.source in {"workspace_search", "workspace_read"}:
            continue
        for name, value in binding.arguments.items():
            add_argument(binding.source, str(name), value)

    if has_task_local_workspace:
        # Public retrieval benchmarks expose a task-local corpus, not a gold request list.
        # Search can be driven by the user question or any document title, and every resource ID
        # is a legal read target. Gold supporting IDs remain scoring metadata only.
        add_argument("workspace_search", "query", example.prompt)
        for document in workspace_documents:
            title = str(document.get("title", "")).strip()
            resource_id = str(document.get("resource_id", "")).strip()
            if title:
                add_argument("workspace_search", "query", title)
            if resource_id:
                add_argument("workspace_read", "resource_id", resource_id)

    live_argument_candidates = example.metadata.get("benchmark_tool_argument_candidates", {})
    if isinstance(live_argument_candidates, dict):
        for source, by_argument in live_argument_candidates.items():
            if not isinstance(by_argument, dict):
                continue
            for name, values in by_argument.items():
                if isinstance(values, (str, bytes)):
                    candidate_values = (values,)
                elif isinstance(values, (list, tuple)):
                    candidate_values = values
                else:
                    continue
                for value in candidate_values:
                    add_argument(str(source), str(name), value)

    anchors = tuple(
        AnchorCandidate(
            anchor=entry.anchor,
            embedding=text_encoder.encode_one(entry.anchor.canonical_key, detach=True),
        )
        for entry in example.grounding_catalog
    )

    object_refs: set[ObjectRef] = set()
    object_refs.update(
        ObjectRef.source(str(descriptor["name"]))
        for descriptor in example.source_descriptors
    )
    object_refs.update(ObjectRef.fact(str(key)) for key in example.protected_facts)
    object_refs.update(
        ObjectRef.cell(target.cell_id)
        for target in example.thought_targets
    )
    object_refs.update(entry.anchor.ref for entry in example.grounding_catalog)
    for binding in example.binding_targets:
        object_refs.update(binding.target_cells)
        object_refs.update(binding.target_display)
    for grounding in example.grounding_targets:
        object_refs.update(link.target for link in grounding.links)
        object_refs.update(anchor.ref for anchor in grounding.anchors)

    objects = tuple(
        ObjectCandidate(
            ref=ref,
            embedding=text_encoder.encode_one(_object_text(ref), detach=True),
        )
        for ref in sorted(object_refs, key=_object_sort_key)
    )
    return ClosedWorldMaterializationCatalog(
        arguments=tuple(arguments),
        anchors=anchors,
        objects=objects,
    )


def teacher_seed_thought(
    example: TrajectoryExample,
    adapter: ILLaDACIDAdapter,
    text_encoder: ILLaDATextEncoder,
) -> CognitiveField:
    field = CognitiveField.empty(
        capacity=adapter.config.max_thought_slots,
        width=adapter.d_model,
    )
    cells = list(field.cells)
    initial = sorted(
        (target for target in example.thought_targets if target.step == 0),
        key=lambda target: (target.slot, target.cell_id),
    )
    next_cell_serial = 0
    for target in initial:
        if target.slot >= field.capacity:
            raise ValueError(
                f"teacher-seeded benchmark thought slot {target.slot} exceeds runtime capacity"
            )
        if cells[target.slot].occupied:
            raise ValueError(
                f"teacher-seeded benchmark has multiple step-0 cells in slot {target.slot}"
            )
        semantic = tuple(
            float(value)
            for value in text_encoder.encode_one(target.semantic_text, detach=True).float().tolist()
        )
        cells[target.slot] = CognitiveCell(
            semantic=semantic,
            token_ids=text_encoder.thought_tokens(
                target.semantic_text, adapter.config.thought_tokens, adapter.eos_token_id
            ),
            cell_id=target.cell_id,
            roles=dict(target.roles),
            uncertainty=target.uncertainty,
            noise=target.noise,
            lifecycle=target.lifecycle,
        )
        if len(target.cell_id) > 1 and target.cell_id[0] == "c" and target.cell_id[1:].isdigit():
            next_cell_serial = max(next_cell_serial, int(target.cell_id[1:]) + 1)
    return CognitiveField(
        cells=tuple(cells),
        step=field.step,
        next_cell_serial=next_cell_serial,
    )


def _object_sort_key(ref: ObjectRef) -> tuple[str, str, tuple[int, int]]:
    return (ref.kind.value, ref.identifier, ref.span or (-1, -1))


def _object_text(ref: ObjectRef) -> str:
    if ref.kind is ObjectKind.DISPLAY_SPAN:
        if ref.span is None:
            raise ValueError("display-span object candidate requires a span")
        return f"{ref.kind.value}:{ref.span[0]}:{ref.span[1]}"
    return f"{ref.kind.value}:{ref.identifier}"
