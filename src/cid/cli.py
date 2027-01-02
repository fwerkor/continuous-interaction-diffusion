from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from cid.accelerator import (
    configure_torch_accelerator,
    distributed_backend,
    resolve_torch_device_type,
    torch_device_available,
    wrap_npu_autocast,
    wrap_torch_autocast,
)
from cid.composed_training import ComposedTrainingConfig, build_composed_distillation
from cid.computational_training import (
    ComputationalTrainingConfig,
    build_computational_training,
)
from cid.contracts import FreshnessDemand, InformationNeed, ModelContext, ModelUpdate
from cid.correction_training import CorrectionTrainingConfig, build_correction_training
from cid.data import (
    TrajectoryExample,
    TrajectoryExampleIndex,
    dump_jsonl,
    index_training_and_validation_jsonl,
    index_training_jsonl,
    is_conditioned_thought_fixture,
    load_jsonl,
)
from cid.dataset import dump_dataset_manifest, inspect_dataset, validate_neural_training_contract
from cid.defaults import (
    DEFAULT_ALLOCATION_THRESHOLD,
    DEFAULT_ANCHOR_PRESENCE_THRESHOLD,
    DEFAULT_ARGUMENT_PRESENCE_THRESHOLD,
    DEFAULT_BINDING_THRESHOLD,
    DEFAULT_CONVERGENCE_THRESHOLD,
    DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
    DEFAULT_DISPLAY_REVISION_FRACTION,
    DEFAULT_DISPLAY_REVISION_MARGIN,
    DEFAULT_LINK_PRESENCE_THRESHOLD,
    DEFAULT_MATERIALIZED_MAX_AGE_S,
    DEFAULT_MAX_ALLOCATIONS_PER_STEP,
    DEFAULT_NEED_TARGET_CELL_THRESHOLD,
    DEFAULT_NEED_TARGET_DISPLAY_THRESHOLD,
    DEFAULT_NEED_THRESHOLD,
    DEFAULT_RETRIEVAL_SIMILARITY_THRESHOLD,
)
from cid.distill import (
    TeacherScheduleConfig,
    compile_teacher_plans,
    dump_teacher_plans,
    dump_teacher_requests,
    dump_teacher_reviews,
    dump_teacher_tasks,
    load_teacher_plans,
    load_teacher_tasks,
    review_teacher_plans,
    teacher_tasks_from_trajectories,
)
from cid.evaluation import display_exact_match, summarize_evaluations
from cid.grounding import ObjectRef
from cid.metrics import summarize_runtime
from cid.multilingual_training import MultilingualTrainingConfig, build_multilingual_training
from cid.runtime import CIDRuntime, RuntimeConfig, SourceRegistry, StaticMappingSource
from cid.self_identity_training import (
    SelfIdentityTrainingConfig,
    build_self_identity_training,
)
from cid.state import CognitiveField, CognitiveRole, DisplayCanvas
from cid.synthetic import SyntheticConfig, generate_synthetic
from cid.tool_restraint_training import (
    ToolRestraintTrainingConfig,
    build_tool_restraint_distillation,
)


class DemoPolicy:
    def __init__(self, target_cell_id: str) -> None:
        self.target_cell_id = target_cell_id

    def step(self, context: ModelContext) -> ModelUpdate:
        time.sleep(0.02)
        need = InformationNeed(
            need_id="latency-spec",
            source_scores={"docs": 1.0},
            arguments={"key": "latency_ms"},
            confidence=1.0,
            freshness=FreshnessDemand.ONCE,
            target_cells=(ObjectRef.cell(self.target_cell_id),),
            target_display=(ObjectRef.display_span(0, 1),),
            promote_to_fact=True,
        )
        if context.percepts:
            value = int(context.percepts[0].observation.value)
            display = context.display.advance((value, 0, 0, 0))
            return ModelUpdate(
                thought=context.thought.advance(context.thought.cells),
                display=display,
                needs=(need,),
                converged=True,
            )
        return ModelUpdate(
            thought=context.thought.advance(context.thought.cells),
            display=context.display.advance(context.display.token_ids),
            needs=(need,),
        )


async def _run_demo() -> None:
    sources = SourceRegistry()
    sources.register(StaticMappingSource("docs", {"latency_ms": 37}, delay_s=0.03))
    runtime = CIDRuntime(sources, RuntimeConfig(max_steps=12, idle_yield_s=0.001))
    thought, need_cell_id = CognitiveField.empty(capacity=4, width=8).allocate(
        roles={CognitiveRole.INFORMATION_NEED: 1.0}
    )
    result = await runtime.run(
        DemoPolicy(need_cell_id),
        thought=thought,
        display=DisplayCanvas.masked(length=4, mask_token_id=-1),
    )
    metrics = summarize_runtime(result)
    print(f"converged={result.converged} steps={result.steps}")
    print(f"display={result.display.token_ids}")
    print(f"protected_facts={[(item.key, item.value) for item in result.facts]}")
    print(
        "interaction="
        f"external:{metrics.external_refreshes} "
        f"projections:{metrics.cognitive_projections} "
        f"model_steps_during_io:{metrics.model_steps_during_io}"
    )


def _generate_synthetic(args: argparse.Namespace) -> None:
    examples = generate_synthetic(
        SyntheticConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
            thought_capacity=args.thought_capacity,
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(examples, output)
    print(f"wrote={len(examples)} path={output}")


def _build_computational_training(args: argparse.Namespace) -> None:
    manifest = build_computational_training(
        tasks_output=args.tasks_output,
        requests_output=args.requests_output,
        causal_jobs_output=args.causal_jobs_output,
        manifest_output=args.manifest_output,
        config=ComputationalTrainingConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
        ),
    )
    print(
        f"tasks={manifest['tasks']} families={len(manifest['family_counts'])} "
        f"tasks_path={manifest['tasks_path']} causal_jobs={manifest['causal_jobs']}"
    )


def _build_correction_training(args: argparse.Namespace) -> None:
    manifest = build_correction_training(
        tasks_output=args.tasks_output,
        requests_output=args.requests_output,
        causal_jobs_output=args.causal_jobs_output,
        manifest_output=args.manifest_output,
        config=CorrectionTrainingConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
        ),
    )
    print(
        f"tasks={manifest['tasks']} families={len(manifest['family_counts'])} "
        f"tasks_path={manifest['tasks_path']} causal_jobs={manifest['causal_jobs']}"
    )


def _build_symbolic_training(args: argparse.Namespace) -> None:
    from cid.symbolic_training import SymbolicTrainingConfig, build_symbolic_training

    manifest = build_symbolic_training(
        tasks_output=args.tasks_output,
        requests_output=args.requests_output,
        causal_jobs_output=args.causal_jobs_output,
        manifest_output=args.manifest_output,
        config=SymbolicTrainingConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
        ),
    )
    print(
        f"tasks={manifest['tasks']} families={len(manifest['family_counts'])} "
        f"tasks_path={manifest['tasks_path']} causal_jobs={manifest['causal_jobs']}"
    )


def _build_self_identity_training(args: argparse.Namespace) -> None:
    manifest = build_self_identity_training(
        contract_path=args.contract,
        tasks_output=args.tasks_output,
        plans_output=args.plans_output,
        reviews_output=args.reviews_output,
        trajectories_output=args.trajectories_output,
        trajectory_manifest_output=args.trajectory_manifest_output,
        reference_manifest_output=args.reference_manifest_output,
        config=SelfIdentityTrainingConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
            variants_per_task=args.variants_per_task,
            thought_capacity=args.thought_capacity,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} accepted={manifest['accepted_plans']} "
        f"trajectories={manifest['compiled_trajectories']} "
        f"transitions={manifest['compiled_transitions']}"
    )


def _build_multilingual_training(args: argparse.Namespace) -> None:
    manifest = build_multilingual_training(
        args.output_dir,
        config=MultilingualTrainingConfig(
            zh_tasks=args.zh_tasks,
            en_zh_tasks=args.en_zh_tasks,
            ja_tasks=args.ja_tasks,
            es_tasks=args.es_tasks,
            schedule_variants=args.schedule_variants,
            seed=args.seed,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"cross_lingual={manifest['cross_lingual_tasks']} output={args.output_dir}"
    )


def _build_composed_training(args: argparse.Namespace) -> None:
    manifest = build_composed_distillation(
        output_dir=args.output_dir,
        reference_manifest_output=args.reference_manifest_output,
        config=ComposedTrainingConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
            variants_per_task=args.variants_per_task,
            thought_capacity=args.thought_capacity,
            min_delay_steps=args.min_delay_steps,
            max_delay_steps=args.max_delay_steps,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"transitions={manifest['compiled_transitions']}"
    )


def _build_tool_restraint_training(args: argparse.Namespace) -> None:
    manifest = build_tool_restraint_distillation(
        source_tasks_path=args.source_tasks,
        source_plans_path=args.source_plans,
        output_dir=args.output_dir,
        reference_manifest_output=args.reference_manifest_output,
        config=ToolRestraintTrainingConfig(
            count=args.count,
            seed=args.seed,
            thought_capacity=args.thought_capacity,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"mode=tools_available_unnecessary"
    )


def _build_deep_tool_restraint_training(args: argparse.Namespace) -> None:
    from cid.deep_restraint_training import (
        DeepToolRestraintConfig,
        build_deep_tool_restraint_distillation,
    )

    manifest = build_deep_tool_restraint_distillation(
        source_tasks_path=args.source_tasks,
        source_plans_path=args.source_plans,
        output_dir=args.output_dir,
        reference_manifest_output=args.reference_manifest_output,
        config=DeepToolRestraintConfig(
            count_per_bucket=args.count_per_bucket,
            min_dependency_depth=args.min_dependency_depth,
            capacity_buckets=tuple(args.capacity_buckets),
            seed=args.seed,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"transitions={manifest['compiled_transitions']} "
        f"mode=tools_available_unnecessary"
    )


def _build_natural_interaction_training(args: argparse.Namespace) -> None:
    from cid.natural_interaction_training import (
        NaturalInteractionConfig,
        build_natural_interaction_augmentation,
    )

    manifest = build_natural_interaction_augmentation(
        source_pairs=(
            (args.public_tasks, args.public_plans),
            (args.interaction_tasks, args.interaction_plans),
        ),
        output_dir=args.output_dir,
        reference_manifest_output=args.reference_manifest_output,
        config=NaturalInteractionConfig(
            thought_capacity=args.thought_capacity,
            variants_per_task=args.variants_per_task,
            min_delay_steps=args.min_delay_steps,
            max_delay_steps=args.max_delay_steps,
            seed=args.seed,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"long_form_targets={manifest['long_form_targets']}"
    )


def _build_natural_public_training(args: argparse.Namespace) -> None:
    import json
    from pathlib import Path

    from cid.natural_public_training import (
        NaturalPublicBuildConfig,
        build_natural_public_component,
        collect_unique_prompts_from_trajectories,
    )

    registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    source_spec = next(item for item in registry["sources"] if item["id"] == args.source)
    quota = int(source_spec["quota"])
    output_dir = args.output_dir or f"data/generated/natural-public-v1/{args.source}"
    reference_manifest_output = (
        args.reference_manifest_output
        or f"data/natural-public-{args.source}-v1.reference-manifest.json"
    )

    exclude_prompts: list[str] = []
    for path in args.exclude_trajectories:
        exclude_prompts.extend(collect_unique_prompts_from_trajectories(path))
    variants = 1 if args.source == "oasst1" else args.variants_per_task
    manifest = build_natural_public_component(
        registry_path=args.registry,
        output_dir=output_dir,
        reference_manifest_output=reference_manifest_output,
        config=NaturalPublicBuildConfig(
            source=args.source,
            quota=quota,
            seed=args.seed,
            thought_capacity=args.thought_capacity,
            variants_per_task=variants,
            min_delay_steps=args.min_delay_steps,
            max_delay_steps=args.max_delay_steps,
        ),
        exclude_prompts=exclude_prompts,
        cache_dir=args.cache_dir,
    )
    print(
        f"source={args.source} tasks={manifest['semantic_tasks']} "
        f"trajectories={manifest['compiled_trajectories']} "
        f"transitions={manifest['compiled_training_transitions']}"
    )


def _build_surface_diverse_training(args: argparse.Namespace) -> None:
    from cid.surface_diversity_training import (
        SurfaceDiversityConfig,
        build_surface_diversified_distillation,
    )

    presets = {
        "composed": (
            "data/generated/composed-teacher-tasks-v1.jsonl",
            "data/generated/composed-teacher-plans-v1.accepted.jsonl",
            "data/generated/composed-v2",
            "data/composed-teacher-v2.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="composed-tool-reasoning-v2",
                file_stem="composed-v2",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
            ),
        ),
        "long-horizon": (
            "data/generated/long-horizon-v1/long-horizon-teacher-tasks-v1.jsonl",
            "data/generated/long-horizon-v1/long-horizon-teacher-plans-v1.accepted.jsonl",
            "data/generated/long-horizon-v2",
            "data/long-horizon-teacher-v2.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="long-horizon-tool-reasoning-v2",
                file_stem="long-horizon-v2",
                thought_capacity=12,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=5,
                seed=args.seed,
                max_tasks=args.max_tasks,
            ),
        ),
        "mechanism-v3": (
            "data/generated/mechanism-teacher-tasks-v1.jsonl",
            "data/generated/mechanism-teacher-plans-v1.accepted.jsonl",
            "data/generated/mechanism-v3",
            "data/mechanism-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="mechanism-teacher-v3",
                file_stem="mechanism-v3",
                thought_capacity=8,
                variants_per_task=4,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_semantic_text=True,
            ),
        ),
        "computational-v3": (
            "data/generated/computational-teacher-tasks-v1.jsonl",
            "data/generated/computational-teacher-plans-v1.accepted.jsonl",
            "data/generated/computational-v3",
            "data/computational-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="computational-teacher-v3",
                file_stem="computational-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_semantic_text=True,
            ),
        ),
        "symbolic-v3": (
            "data/generated/symbolic-teacher-tasks-v1.jsonl",
            "data/generated/symbolic-teacher-plans-v1.accepted.jsonl",
            "data/generated/symbolic-v3",
            "data/symbolic-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="symbolic-teacher-v3",
                file_stem="symbolic-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_semantic_text=True,
            ),
        ),
        "correction-v3": (
            "data/generated/correction-teacher-tasks-v1.jsonl",
            "data/generated/correction-teacher-plans-v1.accepted.jsonl",
            "data/generated/correction-v3",
            "data/correction-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="speculative-local-correction-v3",
                file_stem="correction-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_semantic_text=True,
            ),
        ),
        "composed-v3": (
            "data/generated/composed-v2/composed-v2-teacher-tasks.jsonl",
            "data/generated/composed-v2/composed-v2-teacher-plans.accepted.jsonl",
            "data/generated/composed-v3",
            "data/composed-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="composed-tool-reasoning-v3",
                file_stem="composed-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_prompt=False,
                diversify_semantic_text=True,
            ),
        ),
        "long-horizon-v3": (
            "data/generated/long-horizon-v2/long-horizon-v2-teacher-tasks.jsonl",
            "data/generated/long-horizon-v2/long-horizon-v2-teacher-plans.accepted.jsonl",
            "data/generated/long-horizon-v3",
            "data/long-horizon-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="long-horizon-tool-reasoning-v3",
                file_stem="long-horizon-v3",
                thought_capacity=12,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=5,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_prompt=False,
                diversify_semantic_text=True,
            ),
        ),
        "logic-v3": (
            "data/generated/logic-teacher-tasks-v1.jsonl",
            "data/generated/logic-teacher-plans-v1.accepted.jsonl",
            "data/generated/logic-v3",
            "data/logic-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="complex-logic-reasoning-v3",
                file_stem="logic-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_prompt=False,
                diversify_semantic_text=True,
            ),
        ),
        "self-identity-v3": (
            "data/generated/self-identity-teacher-tasks-v1.jsonl",
            "data/generated/self-identity-teacher-plans-v1.accepted.jsonl",
            "data/generated/self-identity-v3",
            "data/self-identity-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="cid-self-identity-v3",
                file_stem="self-identity-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_prompt=False,
                diversify_semantic_text=True,
            ),
        ),
        "multilingual-v3": (
            "data/generated/multilingual-v1/teacher-tasks-v1.jsonl",
            "data/generated/multilingual-v1/teacher-plans-v1.accepted.jsonl",
            "data/generated/multilingual-v3",
            "data/multilingual-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="multilingual-v3",
                file_stem="multilingual-v3",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_semantic_text=True,
            ),
        ),
        "compositional-v3": (
            "data/generated/compositional-teacher-tasks-v1.jsonl",
            "data/generated/compositional-teacher-plans-v1.accepted.jsonl",
            "data/generated/compositional-v3",
            "data/compositional-teacher-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="compositional-longtail-reasoning-v3",
                file_stem="compositional-v3",
                thought_capacity=128,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_prompt=False,
                diversify_semantic_text=True,
            ),
        ),
        "deep-restraint-v3": (
            "data/generated/deep-tool-restraint-v1/deep-tool-restraint-teacher-tasks-v1.jsonl",
            "data/generated/deep-tool-restraint-v1/deep-tool-restraint-teacher-plans-v1.accepted.jsonl",
            "data/generated/deep-restraint-v3",
            "data/deep-tool-restraint-v3.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="deep-tool-restraint-v3",
                file_stem="deep-restraint-v3",
                thought_capacity=128,
                variants_per_task=1,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=3,
                diversify_prompt=False,
                diversify_semantic_text=True,
            ),
        ),
        "logic-v4": (
            "data/generated/logic-teacher-tasks-v1.jsonl",
            "data/generated/logic-teacher-plans-v1.accepted.jsonl",
            "data/generated/logic-v4",
            "data/logic-teacher-v4.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="complex-logic-reasoning-v4",
                file_stem="logic-v4",
                thought_capacity=8,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=4,
                diversify_prompt=False,
                diversify_semantic_text=True,
                rewrite_semantic_text=True,
            ),
        ),
        "compositional-v4": (
            "data/generated/compositional-teacher-tasks-v1.jsonl",
            "data/generated/compositional-teacher-plans-v1.accepted.jsonl",
            "data/generated/compositional-v4",
            "data/compositional-teacher-v4.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="compositional-longtail-reasoning-v4",
                file_stem="compositional-v4",
                thought_capacity=128,
                variants_per_task=2,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=4,
                diversify_prompt=False,
                diversify_semantic_text=True,
                rewrite_semantic_text=True,
            ),
        ),
        "deep-restraint-v4": (
            "data/generated/deep-tool-restraint-v1/deep-tool-restraint-teacher-tasks-v1.jsonl",
            "data/generated/deep-tool-restraint-v1/deep-tool-restraint-teacher-plans-v1.accepted.jsonl",
            "data/generated/deep-restraint-v4",
            "data/deep-tool-restraint-v4.reference-manifest.json",
            SurfaceDiversityConfig(
                component_name="deep-tool-restraint-v4",
                file_stem="deep-restraint-v4",
                thought_capacity=128,
                variants_per_task=1,
                min_delay_steps=1,
                max_delay_steps=4,
                seed=args.seed,
                max_tasks=args.max_tasks,
                surface_version=4,
                diversify_prompt=False,
                diversify_semantic_text=True,
                rewrite_semantic_text=True,
            ),
        ),
    }
    source_tasks, source_plans, output_dir, reference, config = presets[args.component]
    manifest = build_surface_diversified_distillation(
        source_tasks_path=source_tasks,
        source_plans_path=source_plans,
        output_dir=output_dir,
        reference_manifest_output=reference,
        config=config,
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"signatures={manifest['normalized_prompt_signatures']} output={output_dir}"
    )


def _build_long_horizon_training(args: argparse.Namespace) -> None:
    from cid.long_horizon_training import (
        LongHorizonTrainingConfig,
        build_long_horizon_distillation,
    )

    manifest = build_long_horizon_distillation(
        output_dir=args.output_dir,
        reference_manifest_output=args.reference_manifest_output,
        config=LongHorizonTrainingConfig(
            count_per_family=args.count_per_family,
            seed=args.seed,
            variants_per_task=args.variants_per_task,
            thought_capacity=args.thought_capacity,
            min_delay_steps=args.min_delay_steps,
            max_delay_steps=args.max_delay_steps,
        ),
    )
    print(
        f"tasks={manifest['semantic_tasks']} trajectories={manifest['compiled_trajectories']} "
        f"transitions={manifest['compiled_transitions']} "
        f"depth4_plus={manifest['depth_4_plus_tasks']}"
    )


def _build_compositional_training(args: argparse.Namespace) -> None:
    from cid.compositional_training import (
        CompositionalTrainingConfig,
        build_compositional_training_streaming,
    )

    result = build_compositional_training_streaming(
        args.output_dir,
        CompositionalTrainingConfig(
            seed=args.seed,
            variants_per_task=args.variants_per_task,
            probe_variants_per_task=args.probe_variants_per_task,
        ),
    )
    print(
        f"train_tasks={result['train_tasks']} "
        f"train_trajectories={result['train_trajectories']} "
        f"probe_tasks={result['probe_tasks']} "
        f"max_live_cells={result['train_manifest']['audit']['max_live_cells']} "
        f"output_dir={args.output_dir}"
    )


def _prepare_distillation(args: argparse.Namespace) -> None:
    from cid.causal_distill import dump_causal_teacher_jobs

    examples = load_jsonl(args.data)
    tasks = teacher_tasks_from_trajectories(examples)
    tasks_output = Path(args.tasks_output)
    requests_output = Path(args.requests_output)
    tasks_output.parent.mkdir(parents=True, exist_ok=True)
    requests_output.parent.mkdir(parents=True, exist_ok=True)
    dump_teacher_tasks(tasks, tasks_output)
    dump_teacher_requests(tasks, requests_output)
    if args.causal_jobs_output:
        causal_output = Path(args.causal_jobs_output)
        causal_output.parent.mkdir(parents=True, exist_ok=True)
        dump_causal_teacher_jobs(tasks, causal_output)
    print(
        f"tasks={len(tasks)} tasks_path={tasks_output} requests_path={requests_output} "
        f"causal_jobs={args.causal_jobs_output}"
    )


def _compile_distillation(args: argparse.Namespace) -> None:
    tasks = load_teacher_tasks(args.tasks)
    plans = load_teacher_plans(args.plans)
    examples = compile_teacher_plans(
        tasks,
        plans,
        TeacherScheduleConfig(
            thought_capacity=args.thought_capacity,
            min_delay_steps=args.min_delay_steps,
            max_delay_steps=args.max_delay_steps,
            variants_per_task=args.variants_per_task,
            seed=args.seed,
        ),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(examples, output)
    transition_count = sum(
        max(0, len({target.step for target in example.thought_targets}) - 1) for example in examples
    )
    print(f"compiled={len(examples)} transitions={transition_count} path={output}")


def _review_distillation(args: argparse.Namespace) -> None:
    tasks = load_teacher_tasks(args.tasks)
    plans = load_teacher_plans(args.plans)
    reviews = review_teacher_plans(tasks, plans)
    accepted_ids = {review.task_id for review in reviews if review.accepted}
    accepted = tuple(plan for plan in plans if plan.task_id in accepted_ids)

    plans_output = Path(args.accepted_plans_output)
    report_output = Path(args.report_output)
    plans_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    dump_teacher_plans(accepted, plans_output)
    dump_teacher_reviews(reviews, report_output)
    rejected = len(reviews) - len(accepted)
    print(
        f"reviewed={len(reviews)} accepted={len(accepted)} rejected={rejected} "
        f"plans_path={plans_output} report_path={report_output}"
    )


def _dataset_manifest(args: argparse.Namespace) -> None:
    manifest = inspect_dataset(args.data)
    output = Path(args.output)
    dump_dataset_manifest(manifest, output)
    print(
        f"examples={manifest.examples} transitions={manifest.transitions} "
        f"sha256={manifest.sha256} path={output}"
    )


def _migrate_dataset_contract_v3(args: argparse.Namespace) -> None:
    from cid.dataset_contract_v3 import migrate_dataset_contract_v3

    manifest = migrate_dataset_contract_v3(args.data, args.output, args.manifest_output)
    print(
        f"examples={manifest['examples']} bindings={manifest['bindings']} "
        f"multi_cell={manifest['multi_cell_bindings']} "
        f"display_routed={manifest['display_routed_bindings']} "
        f"sha256={manifest['sha256']} path={args.output}"
    )


def _build_contract_v3_validation(args: argparse.Namespace) -> None:
    from cid.validation_dataset import build_contract_v3_validation

    manifest = build_contract_v3_validation(
        args.reasoning_source,
        args.output,
        args.manifest_output,
        total_examples=args.examples,
        tool_examples=args.tool_examples,
        seed=args.seed,
    )
    print(
        f"examples={manifest['examples']} tool_examples={manifest['tool_examples']} "
        f"tool_fraction={manifest['tool_fraction']:.4f} sha256={manifest['sha256']} "
        f"path={args.output}"
    )


def _migrate_dataset_contract_v4(args: argparse.Namespace) -> None:
    from cid.dataset_contract_v4 import migrate_dataset_contract_v4

    manifest = migrate_dataset_contract_v4(
        args.data,
        args.output,
        args.manifest_output,
        curated_path=args.curated_data,
    )
    print(
        f"examples={manifest['examples']} base={manifest['base_examples']} "
        f"curated={manifest['curated_examples']} rewrites={manifest['status_rewrites']} "
        f"settle_steps={manifest['appended_settle_steps']} sha256={manifest['sha256']} "
        f"path={args.output}"
    )


def _build_contract_v4_validation(args: argparse.Namespace) -> None:
    from cid.validation_dataset_v4 import build_contract_v4_validation

    manifest = build_contract_v4_validation(
        args.reasoning_source,
        args.output,
        args.manifest_output,
        total_examples=args.examples,
        tool_examples=args.tool_examples,
        curated_examples=args.curated_examples,
        seed=args.seed,
    )
    print(
        f"examples={manifest['examples']} tool_examples={manifest['tool_examples']} "
        f"tool_fraction={manifest['tool_fraction']:.4f} sha256={manifest['sha256']} "
        f"path={args.output}"
    )


def _build_curated_v4_training(args: argparse.Namespace) -> None:
    from cid.curated_v4_training import CuratedV4Config, build_curated_v4_training

    manifest = build_curated_v4_training(
        args.output,
        args.manifest_output,
        CuratedV4Config(
            count_per_family=args.count_per_family,
            seed=args.seed,
            thought_capacity=args.thought_capacity,
            training_weight=args.training_weight,
        ),
    )
    print(
        f"examples={manifest['examples']} archetypes={manifest['hand_authored_archetypes']} "
        f"training_weight={manifest['training_weight']} sha256={manifest['sha256']} "
        f"path={args.output}"
    )


def _materialize_trajectory_mixture(args: argparse.Namespace) -> None:
    from cid.trajectory_mixture import materialize_trajectory_mixture

    manifest = materialize_trajectory_mixture(args.spec, args.output, args.manifest_output)
    print(
        f"examples={manifest['examples']} transitions={manifest['transitions']} "
        f"sha256={manifest['sha256']} path={args.output} manifest={args.manifest_output}"
    )


def _audit_training_data(args: argparse.Namespace) -> None:
    from cid.training_audit import audit_training_trajectories

    audit = audit_training_trajectories(args.data)
    print(json.dumps(audit.to_dict(), ensure_ascii=False, sort_keys=True))
    if args.strict and not audit.ok:
        raise SystemExit(2)


def _build_public_task_pool(args: argparse.Namespace) -> None:
    from cid.public_tasks import build_public_task_pool

    manifest = build_public_task_pool(args.registry, args.output, args.manifest_output)
    print(
        f"tasks={manifest['tasks']} sha256={manifest['sha256']} "
        f"output={args.output} manifest={args.manifest_output}"
    )


def _prepare_public_distillation(args: argparse.Namespace) -> None:
    from cid.public_training import PublicTrainingConfig, prepare_public_distillation

    manifest = prepare_public_distillation(
        args.data,
        args.tasks_output,
        args.requests_output,
        args.manifest_output,
        PublicTrainingConfig(
            split=args.split,
            seed=args.seed,
            unnecessary_tool_fraction=args.unnecessary_tool_fraction,
        ),
        causal_jobs_output=args.causal_jobs_output,
    )
    print(
        f"tasks={manifest['tasks']} split={manifest['split']} "
        f"modes={manifest['mode_counts']} tasks_path={args.tasks_output} "
        f"requests_path={args.requests_output} causal_jobs={args.causal_jobs_output} "
        f"manifest={args.manifest_output}"
    )


def _teacher_wave_export(args: argparse.Namespace) -> None:
    from cid.teacher_wave import export_teacher_wave

    report = export_teacher_wave(
        args.jobs,
        args.state,
        args.output,
        max_requests=args.max_requests,
    )
    print(
        f"jobs={report['jobs']} complete_tasks={report['complete_tasks']} "
        f"exported={report['exported_requests']} path={args.output}"
    )


def _teacher_wave_import(args: argparse.Namespace) -> None:
    from cid.teacher_wave import import_teacher_wave

    report = import_teacher_wave(
        args.jobs,
        args.requests,
        args.responses,
        args.state,
        rejects_path=args.rejects_output,
    )
    print(
        f"imported={report['imported']} unchanged={report['unchanged']} "
        f"rejected={report['rejected']} state_records={report['state_records']} "
        f"state={args.state}"
    )


def _teacher_wave_finalize(args: argparse.Namespace) -> None:
    from cid.teacher_wave import finalize_teacher_wave

    tasks = load_teacher_tasks(args.tasks)
    plans = finalize_teacher_wave(tasks, args.jobs, args.state, args.output)
    print(f"plans={len(plans)} path={args.output}")


def _teacher_wave_status(args: argparse.Namespace) -> None:
    from cid.teacher_wave import teacher_wave_status

    report = teacher_wave_status(args.jobs, args.state)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


def _teacher_agent_checkout(args: argparse.Namespace) -> None:
    from cid.teacher_agent import checkout_teacher_agent_batch

    report = checkout_teacher_agent_batch(
        args.jobs,
        args.state,
        args.workspace,
        max_requests=args.max_requests,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


def _teacher_agent_commit(args: argparse.Namespace) -> None:
    from cid.teacher_agent import commit_teacher_agent_batch

    report = commit_teacher_agent_batch(args.workspace)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _benchmark_code_provenance() -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        completed = subprocess.run(
            ("git", *args),
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip() if completed.returncode == 0 else ""

    return {
        "git_commit": git("rev-parse", "HEAD") or None,
        "git_dirty": bool(git("status", "--porcelain")),
    }


def _benchmark_device_name(torch_module, device_type: str, device) -> str | None:
    if device_type == "cuda":
        return str(torch_module.cuda.get_device_name(device))
    accelerator = getattr(torch_module, device_type, None)
    getter = getattr(accelerator, "get_device_name", None)
    if callable(getter):
        try:
            return str(getter(device))
        except (RuntimeError, TypeError):
            return None
    return platform.processor() or None


def _benchmark_qa_tokens(value: str) -> tuple[str, ...]:
    import re
    import string

    lowered = value.casefold()
    no_punctuation = "".join(" " if char in string.punctuation else char for char in lowered)
    tokens = re.sub(r"\b(a|an|the)\b", " ", no_punctuation).split()
    return tuple(tokens)


def _benchmark_qa_f1(prediction: str, reference: str) -> float:
    from collections import Counter

    predicted = _benchmark_qa_tokens(prediction)
    expected = _benchmark_qa_tokens(reference)
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def _benchmark_task_metrics(example: TrajectoryExample, prediction: str) -> dict[str, object]:
    metadata = dict(example.metadata)
    choices = metadata.get("choices")
    answer_index = metadata.get("answer_index")
    result: dict[str, object] = {
        "answer_exact": display_exact_match(prediction, example.target_display),
        "qa_f1": _benchmark_qa_f1(prediction, example.target_display),
    }
    if isinstance(choices, (list, tuple)) and isinstance(answer_index, int):
        labels = metadata.get("choice_labels")
        if not isinstance(labels, (list, tuple)) or len(labels) != len(choices):
            labels = tuple(chr(ord("A") + index) for index in range(len(choices)))
        matching = [
            index
            for index, (label, choice) in enumerate(zip(labels, choices, strict=True))
            if display_exact_match(prediction, str(choice))
            or display_exact_match(prediction, str(label))
        ]
        predicted_index = matching[0] if len(matching) == 1 else None
        result.update(
            {
                "choice_scored": True,
                "choice_prediction_index": predicted_index,
                "choice_prediction_label": (
                    str(labels[predicted_index]) if predicted_index is not None else None
                ),
                "choice_answer_index": answer_index,
                "choice_correct": predicted_index == answer_index,
            }
        )
    else:
        result["choice_scored"] = False
    return result


def _summarize_benchmark_task_metrics(examples, results) -> dict[str, object]:
    case_metrics = [
        _benchmark_task_metrics(example, result.final_text)
        for example, result in zip(examples, results, strict=True)
    ]
    choice_rows = [item for item in case_metrics if item["choice_scored"]]
    return {
        "answer_exact_accuracy": (
            sum(bool(item["answer_exact"]) for item in case_metrics) / len(case_metrics)
            if case_metrics
            else 0.0
        ),
        "mean_qa_f1": (
            sum(float(item["qa_f1"]) for item in case_metrics) / len(case_metrics)
            if case_metrics
            else 0.0
        ),
        "choice_tasks": len(choice_rows),
        "choice_accuracy": (
            sum(bool(item["choice_correct"]) for item in choice_rows) / len(choice_rows)
            if choice_rows
            else None
        ),
        "choice_unmapped": sum(
            item.get("choice_prediction_index") is None for item in choice_rows
        ),
    }


def _fail_distributed_rank(dist, error: BaseException) -> None:
    """Report local failures before any potentially collective process-group teardown.

    A peer can already be inside an all-reduce. NCCL shutdown is not safe in
    that situation: it hides the original exception until the collective
    times out. torchrun owns the rank processes and terminates peers after
    a nonzero exit, so bypass Python/CUDA shutdown on a failed multi-rank
    worker, after preserving the real traceback in the elastic error file.
    Single-process callers retain normal exception handling and cleanup.
    """
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    import sys
    import traceback

    print(f"CID_DISTRIBUTED_RANK_FAILURE rank={dist.get_rank()}", file=sys.stderr, flush=True)
    traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()
    try:
        from torch.distributed.elastic.multiprocessing.errors import get_error_handler
        get_error_handler().record_exception(error)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
    os._exit(1)


def _benchmark(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist
    import transformers
    from safetensors.torch import load_file as load_safetensors

    from cid.model import (
        CIDMaterializerConfig,
        ILLaDACIDAdapter,
        ILLaDACIDConfig,
        gather_stage_b_parameter_state,
        load_cid_adapter_checkpoint,
        load_cid_adapter_from_pretrained,
        load_cid_adapter_parameter_state,
        load_cid_model_from_pretrained,
        load_stage_b_model_checkpoint,
        load_stage_b_semantic_encoder,
        wrap_stage_b_fsdp,
    )
    from cid.model.benchmark import run_neural_benchmark_case
    from cid.model.encoding import ILLaDATextEncoder
    from cid.model.loading import apply_neural_contract_compatibility, load_cid_tokenizer

    checkpoint = Path(args.checkpoint)
    release = args.checkpoint_kind == "release"
    stage_b = args.checkpoint_kind in {"stage-b", "release"}
    stage_b_sharded = stage_b and checkpoint.is_dir()
    if release:
        stage_b_sharded = False
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = stage_b_sharded
    device_type = resolve_torch_device_type(torch, args.device)
    unified_release = False
    if release:
        release_config = json.loads((checkpoint / "cid_config.json").read_text(encoding="utf-8"))
        hf_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        unified_release = hf_config.get("model_type") == "cid"
        adapter_config = ILLaDACIDConfig(**release_config["adapter_config"])
        semantic_pooling = str(release_config.get("semantic_pooling", "mean-v1"))
        configure_torch_accelerator(torch, device_type, local_rank)
        device = torch.device(device_type)
        model_reference = str(checkpoint)
    elif stage_b_sharded:
        if world_size < 2:
            raise RuntimeError(
                "sharded Stage B benchmark must run under multi-accelerator torchrun"
            )
        if device_type == "cpu":
            raise RuntimeError("sharded Stage B benchmark requires CUDA GPUs or Ascend NPUs")
        configure_torch_accelerator(torch, device_type, local_rank)
        dist.init_process_group(backend=distributed_backend(device_type))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(device_type, local_rank)
        metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
        adapter_config = ILLaDACIDConfig(**metadata["adapter_config"])
        semantic_pooling = str(metadata.get("semantic_pooling", "mean-v1"))
    else:
        if world_size > 1:
            raise RuntimeError("unsharded benchmark checkpoints are single-process; omit torchrun")
        configure_torch_accelerator(torch, device_type, local_rank)
        device = torch.device(device_type)
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        adapter_config = ILLaDACIDConfig(**raw["adapter_config"])
        semantic_pooling = str(
            raw.get("trainer_config", {}).get("semantic_pooling", "mean-v1")
        )

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]
    model_reference = str(checkpoint) if release else args.model
    tokenizer = load_cid_tokenizer(model_reference)

    try:

        def load_adapter() -> ILLaDACIDAdapter:
            return load_cid_adapter_from_pretrained(
                model_reference,
                config=adapter_config,
                freeze_backbone=True,
                torch_dtype=torch.float32 if stage_b else dtype,
                low_cpu_mem_usage=True,
            ).to(device)

        adapter = None
        cid_model = None
        if unified_release:
            cid_model = load_cid_model_from_pretrained(
                model_reference,
                low_cpu_mem_usage=True,
            )
            adapter = cid_model.cid_adapter.to(device)
        elif stage_b_sharded:
            for loading_rank in range(world_size):
                if rank == loading_rank:
                    adapter = load_adapter()
                dist.barrier()
        else:
            adapter = load_adapter()
        if adapter is None:
            raise RuntimeError("failed to load benchmark CID adapter")

        if release:
            adapter.set_backbone_trainable(True)
            if device_type == "npu":
                adapter.set_device_value_validation(False)
            if unified_release:
                if cid_model is None:
                    raise RuntimeError("unified CID release model was not loaded")
                text_encoder = cid_model.make_text_encoder(
                    tokenizer,
                    device=device,
                    embedding_device="cpu",
                )
            else:
                legacy_contract_version = int(release_config.get("neural_contract_version", 4))
                load_cid_adapter_parameter_state(
                    adapter,
                    load_safetensors(str(checkpoint / "cid_adapter.safetensors"), device="cpu"),
                )
                semantic_state = apply_neural_contract_compatibility(
                    adapter,
                    dict(
                        torch.load(
                            checkpoint / "semantic-embedding.pt",
                            map_location="cpu",
                            weights_only=False,
                        )
                    ),
                    neural_contract_version=legacy_contract_version,
                )
                text_encoder = ILLaDATextEncoder.from_frozen_snapshot_state(
                    adapter,
                    tokenizer,
                    semantic_state,
                    device=device,
                    embedding_device="cpu",
                )
            if device_type == "npu":
                forward_model = wrap_npu_autocast(torch, adapter, dtype=dtype)
            elif dtype is not torch.float32:
                forward_model = wrap_torch_autocast(
                    torch,
                    adapter,
                    device_type=device_type,
                    dtype=dtype,
                )
            else:
                forward_model = adapter
        elif stage_b:
            has_saved_semantic_snapshot = (
                isinstance(metadata.get("semantic_embedding_snapshot"), dict)
                if stage_b_sharded
                else "semantic_embedding_snapshot" in raw
            )
            legacy_text_encoder = (
                None
                if has_saved_semantic_snapshot
                else ILLaDATextEncoder.from_frozen_snapshot(
                    adapter,
                    tokenizer,
                    device=device,
                    dtype=dtype,
                    pooling_mode=semantic_pooling,
                )
            )
            adapter.set_backbone_trainable(True)
            if device_type == "npu":
                adapter.set_device_value_validation(False)
            if stage_b_sharded:
                forward_model = wrap_stage_b_fsdp(
                    adapter,
                    device_id=device,
                    compute_dtype=dtype,
                )
                saved_text_encoder = load_stage_b_model_checkpoint(
                    forward_model,
                    adapter,
                    checkpoint,
                    tokenizer=tokenizer,
                    semantic_device=device,
                    semantic_embedding_device="cpu",
                )
                text_encoder = saved_text_encoder or legacy_text_encoder
            else:
                text_encoder = (
                    load_stage_b_semantic_encoder(
                        adapter,
                        tokenizer,
                        checkpoint,
                        device=device,
                        embedding_device="cpu",
                    )
                    if "semantic_embedding_snapshot" in raw
                    else legacy_text_encoder
                )
            if text_encoder is None:
                raise RuntimeError("failed to restore Stage B semantic encoder")
            if stage_b_sharded:
                parameter_state = gather_stage_b_parameter_state(forward_model, adapter)
                dist.barrier()
                dist.destroy_process_group()
                distributed = False
                if rank != 0:
                    return
                if parameter_state is None:
                    raise RuntimeError("rank 0 did not receive the gathered Stage B state")

                import gc

                del forward_model, adapter
                gc.collect()
                accelerator = getattr(torch, device_type, None)
                empty_cache = getattr(accelerator, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()

                adapter = load_adapter()
                adapter.set_backbone_trainable(True)
                if device_type == "npu":
                    adapter.set_device_value_validation(False)
                load_cid_adapter_parameter_state(adapter, parameter_state)
                del parameter_state
                if device_type == "npu":
                    forward_model = wrap_npu_autocast(torch, adapter, dtype=dtype)
                elif dtype is not torch.float32:
                    forward_model = wrap_torch_autocast(
                        torch,
                        adapter,
                        device_type=device_type,
                        dtype=dtype,
                    )
                else:
                    forward_model = adapter
            else:
                load_cid_adapter_checkpoint(adapter, checkpoint, tokenizer=tokenizer)
                forward_model = (
                    wrap_npu_autocast(torch, adapter, dtype=dtype)
                    if device_type == "npu"
                    else adapter
                )
        else:
            if dtype is not torch.float32:
                # Stage A keeps trainable CID modules in FP32 even though the frozen
                # backbone is stored and computed in low precision.
                adapter.set_cid_modules_dtype(torch.float32)
            load_cid_adapter_checkpoint(adapter, checkpoint, tokenizer=tokenizer)
            text_encoder = ILLaDATextEncoder(
                adapter, tokenizer, pooling_mode=semantic_pooling
            )
            # Stage A is trained with a low-precision frozen backbone, FP32 CID
            # parameters, and low-precision autocast.  Keep the exact same numeric
            # contract at inference time: casting the CID heads/fusion modules down
            # to BF16 can move thresholded allocation/need/convergence decisions and
            # send the closed-loop runtime down a completely different trajectory.
            if dtype is not torch.float32:
                forward_model = wrap_torch_autocast(
                    torch,
                    adapter,
                    device_type=device_type,
                    dtype=dtype,
                )
            else:
                forward_model = adapter

        if args.stage_c_adapter:
            from cid.stage_c import load_display_adapter

            load_display_adapter(args.stage_c_adapter, adapter)
        adapter.eval()
        forward_model.eval()
        data_path = Path(args.data)
        all_examples = load_jsonl(data_path)
        dataset_examples = len(all_examples)
        if args.shard_count <= 0:
            raise ValueError("benchmark shard count must be positive")
        if not 0 <= args.shard_index < args.shard_count:
            raise ValueError("benchmark shard index must be in [0, shard_count)")
        examples = all_examples[args.shard_index :: args.shard_count]
        if args.max_examples is not None:
            examples = examples[: args.max_examples]
        if not examples:
            raise ValueError("benchmark dataset is empty")

        materializer_config = CIDMaterializerConfig(
            allocation_threshold=args.allocation_threshold,
            convergence_threshold=args.convergence_threshold,
            need_threshold=args.need_threshold,
            need_target_cell_threshold=args.need_target_cell_threshold,
            need_target_display_threshold=args.need_target_display_threshold,
            argument_presence_threshold=args.argument_presence_threshold,
            anchor_presence_threshold=args.anchor_presence_threshold,
            link_presence_threshold=args.link_presence_threshold,
            retrieval_similarity_threshold=args.retrieval_similarity_threshold,
            max_allocations_per_step=args.max_allocations_per_step,
            max_age_s=args.max_age_s,
            preserve_stable_semantics=args.preserve_stable_semantics,
        )
        runtime_config = RuntimeConfig(
            max_steps=args.max_steps,
            max_wall_time_s=args.max_wall_time_s,
            binding_threshold=args.binding_threshold,
            idle_yield_s=args.idle_yield_s,
            trace_display=args.trace_display,
            reclamation_grace_steps=args.reclamation_grace_steps,
            reclamation_low_watermark=args.reclamation_low_watermark,
            reclamation_target_watermark=args.reclamation_target_watermark,
        )

        async def run_cases():
            results = []
            for index, example in enumerate(examples, start=1):
                result = await run_neural_benchmark_case(
                    adapter,
                    tokenizer,
                    example,
                    text_encoder=text_encoder,
                    forward_model=forward_model,
                    seed_teacher_state=args.seed_teacher_state,
                    denoising_steps=args.denoising_steps,
                    display_canvas_tokens=args.display_canvas_tokens,
                    display_revision_fraction=args.display_revision_fraction,
                    display_revision_margin=args.display_revision_margin,
                    display_repetition_score_multiplier=args.display_repetition_score_multiplier,
                    display_max_reveals_per_step=args.display_max_reveals_per_step,
                    display_ban_non_eos_specials=args.display_ban_non_eos_specials,
                    materializer_config=materializer_config,
                    runtime_config=runtime_config,
                    seed=args.seed,
                    replay_source_mode=args.replay_source_mode,
                )
                results.append(result)
                if distributed:
                    dist.barrier()
                if rank == 0 and args.progress_every and index % args.progress_every == 0:
                    print(f"benchmarked={index}/{len(examples)}")
            return tuple(results)

        if device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        benchmark_started_wall = time.time()
        benchmark_started_mono = time.monotonic()
        results = asyncio.run(run_cases())
        benchmark_elapsed_s = time.monotonic() - benchmark_started_mono
        benchmark_finished_wall = time.time()
        if rank == 0:
            output = Path(args.output)
            summary_output = Path(args.summary_output)
            output.parent.mkdir(parents=True, exist_ok=True)
            summary_output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", encoding="utf-8") as handle:
                for example, result in zip(examples, results, strict=True):
                    record = result.to_dict()
                    record["replay_source_mode"] = args.replay_source_mode
                    record["target_display"] = example.target_display
                    record["metadata"] = dict(example.metadata)
                    record["task_metrics"] = _benchmark_task_metrics(example, result.final_text)
                    handle.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
            summary = summarize_evaluations(tuple(result.evaluation for result in results))
            task_metrics = _summarize_benchmark_task_metrics(examples, results)
            peak_memory = None
            if device_type == "cuda":
                peak_memory = {
                    "allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                }
            payload = {
                "checkpoint": str(checkpoint),
                "checkpoint_kind": args.checkpoint_kind,
                "model": model_reference,
                "code": _benchmark_code_provenance(),
                "dataset": {
                    "path": str(data_path),
                    "sha256": _sha256_file(data_path),
                    "total_examples": dataset_examples,
                    "examples": len(examples),
                    "shard_index": args.shard_index,
                    "shard_count": args.shard_count,
                },
                "environment": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "transformers": str(transformers.__version__),
                    "device_type": device_type,
                    "device": str(device),
                    "device_name": _benchmark_device_name(torch, device_type, device),
                    "cuda_version": getattr(torch.version, "cuda", None),
                    "peak_memory": peak_memory,
                },
                "precision": {
                    "backbone_compute_dtype": args.dtype,
                    "cid_parameter_dtype": (
                        "fp32" if args.checkpoint_kind == "stage-a" else "checkpoint"
                    ),
                },
                "seed": args.seed,
                "seed_teacher_state": args.seed_teacher_state,
                "benchmark_config": {
                    "replay_source_mode": args.replay_source_mode,
                    "denoising_steps": args.denoising_steps,
                    "max_steps": args.max_steps,
                    "max_wall_time_s": args.max_wall_time_s,
                    "display_revision_fraction": args.display_revision_fraction,
                    "display_revision_margin": args.display_revision_margin,
                    "display_repetition_score_multiplier": (
                        args.display_repetition_score_multiplier
                    ),
                    "allocation_threshold": args.allocation_threshold,
                    "convergence_threshold": args.convergence_threshold,
                    "need_threshold": args.need_threshold,
                    "need_target_cell_threshold": args.need_target_cell_threshold,
                    "need_target_display_threshold": args.need_target_display_threshold,
                    "argument_presence_threshold": args.argument_presence_threshold,
                    "anchor_presence_threshold": args.anchor_presence_threshold,
                    "link_presence_threshold": args.link_presence_threshold,
                    "retrieval_similarity_threshold": args.retrieval_similarity_threshold,
                    "max_allocations_per_step": args.max_allocations_per_step,
                    "max_age_s": args.max_age_s,
                    "binding_threshold": args.binding_threshold,
                    "idle_yield_s": args.idle_yield_s,
                    "trace_display": args.trace_display,
                    "reclamation_grace_steps": args.reclamation_grace_steps,
                    "reclamation_low_watermark": args.reclamation_low_watermark,
                    "reclamation_target_watermark": args.reclamation_target_watermark,
                },
                "display_canvas_tokens": (
                    adapter.config.display_canvas_tokens
                    if args.display_canvas_tokens is None
                    else args.display_canvas_tokens
                ),
                "timing": {
                    "started_unix_s": benchmark_started_wall,
                    "finished_unix_s": benchmark_finished_wall,
                    "outer_wall_time_s": benchmark_elapsed_s,
                    "examples_per_second": (
                        len(results) / benchmark_elapsed_s if benchmark_elapsed_s > 0 else 0.0
                    ),
                },
                "task_metrics": task_metrics,
                "metrics": asdict(summary),
            }
            summary_output.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"tasks={summary.tasks} exact={summary.exact_display_accuracy:.4f} "
                f"converged={summary.convergence_rate:.4f} "
                f"coverage={summary.observation_coverage:.4f} "
                f"tool_wait={summary.tool_wait_ratio:.4f} "
                f"hidden={summary.latency_hidden_ratio:.4f} output={output}"
            )
    except BaseException as error:
        if distributed:
            _fail_distributed_rank(dist, error)
        raise
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def _trajectory_split(example: TrajectoryExample) -> str | None:
    split = str(example.metadata.get("split", "")).strip().lower()
    return split if split in {"train", "validation", "test"} else None


def _load_explicit_validation_examples(
    validation_data_path: str | Path,
    *,
    max_validation_examples: int | None,
) -> tuple[TrajectoryExample, ...]:
    validation_source = load_jsonl(validation_data_path)
    validation_labels = tuple(_trajectory_split(example) for example in validation_source)
    if any(label is not None for label in validation_labels):
        validation_examples = tuple(
            example
            for example, label in zip(validation_source, validation_labels, strict=True)
            if label == "validation"
        )
        if not validation_examples:
            raise ValueError("--validation-data contains split labels but no validation examples")
    else:
        validation_examples = validation_source
    if max_validation_examples is not None:
        validation_examples = validation_examples[:max_validation_examples]
    return validation_examples


def _index_train_and_load_validation_examples(
    data_path: str | Path,
    *,
    validation_data_path: str | Path | None,
    max_examples: int | None,
    max_validation_examples: int | None,
) -> tuple[tuple[TrajectoryExampleIndex, ...], tuple[TrajectoryExample, ...]]:
    """Keep training data compact while materializing only held-out trajectories."""

    if max_validation_examples is not None and max_validation_examples < 0:
        raise ValueError("max_validation_examples must be non-negative when set")
    if validation_data_path is None:
        training_examples, validation_examples = index_training_and_validation_jsonl(
            data_path,
            max_examples=max_examples,
            max_validation_examples=max_validation_examples,
        )
    else:
        training_examples = index_training_jsonl(data_path, max_examples=max_examples)
        validation_examples = _load_explicit_validation_examples(
            validation_data_path,
            max_validation_examples=max_validation_examples,
        )
    validation_ids = {example.example_id for example in validation_examples}
    overlapping_ids = validation_ids.intersection(
        example.example_id for example in training_examples
    )
    if overlapping_ids:
        sample = sorted(overlapping_ids)[:3]
        raise ValueError(
            "training and validation data overlap by example_id: " + ", ".join(sample)
        )
    return training_examples, validation_examples


def _load_train_and_validation_examples(
    data_path: str | Path,
    *,
    validation_data_path: str | Path | None,
    max_examples: int | None,
    max_validation_examples: int | None,
) -> tuple[tuple[TrajectoryExample, ...], tuple[TrajectoryExample, ...]]:
    examples = load_jsonl(data_path)
    has_split_labels = any(_trajectory_split(example) is not None for example in examples)
    if has_split_labels:
        training_examples = tuple(
            example
            for example in examples
            if _trajectory_split(example) in {None, "train"}
        )
        inline_validation = tuple(
            example for example in examples if _trajectory_split(example) == "validation"
        )
    else:
        training_examples = examples
        inline_validation = ()

    if validation_data_path is not None:
        validation_examples = _load_explicit_validation_examples(
            validation_data_path,
            max_validation_examples=max_validation_examples,
        )
    else:
        validation_examples = inline_validation

    if max_examples is not None:
        training_examples = training_examples[:max_examples]
    if max_validation_examples is not None and validation_data_path is None:
        validation_examples = validation_examples[:max_validation_examples]
    if not training_examples:
        raise ValueError("training data contains no train examples")

    training_ids = {example.example_id for example in training_examples}
    overlapping_ids = training_ids.intersection(
        example.example_id for example in validation_examples
    )
    if overlapping_ids:
        sample = sorted(overlapping_ids)[:3]
        raise ValueError(
            "training and validation data overlap by example_id: " + ", ".join(sample)
        )
    return training_examples, validation_examples


def _aggregate_validation_report(
    report,
    *,
    torch_module,
    dist_module,
    device,
    device_type: str,
    distributed: bool,
) -> dict[str, object]:
    component_names = tuple(sorted(report.component_mean_losses))
    behavior_names = tuple(sorted(report.behavior_counts))
    values = [
        report.mean_loss * report.transitions,
        report.raw_mean_loss * report.transitions,
        float(report.transitions),
    ]
    values.extend(
        report.component_mean_losses[name] * report.transitions
        for name in component_names
    )
    values.extend(report.behavior_counts[name] for name in behavior_names)
    aggregate = torch_module.tensor(
        values,
        device=device,
        dtype=torch_module.float32 if device_type == "npu" else torch_module.float64,
    )
    if distributed:
        dist_module.all_reduce(aggregate)
    transition_count = int(aggregate[2])
    component_offset = 3
    behavior_offset = component_offset + len(component_names)
    component_losses = {
        name: float(aggregate[component_offset + index] / aggregate[2])
        for index, name in enumerate(component_names)
    }
    behavior_counts = {
        name: float(aggregate[behavior_offset + index])
        for index, name in enumerate(behavior_names)
    }

    def safe_ratio(numerator: float, denominator: float) -> float | None:
        return numerator / denominator if denominator > 0.0 else None

    tp = behavior_counts.get("need_tp", 0.0)
    fp = behavior_counts.get("need_fp", 0.0)
    fn = behavior_counts.get("need_fn", 0.0)
    tn = behavior_counts.get("need_tn", 0.0)
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0.0
        else None
    )
    behavior_metrics = {
        "need_precision": precision,
        "need_recall": recall,
        "need_f1": f1,
        "need_false_positive_rate": safe_ratio(fp, fp + tn),
        "source_accuracy": safe_ratio(
            behavior_counts.get("source_correct", 0.0),
            behavior_counts.get("source_total", 0.0),
        ),
        "convergence_accuracy": safe_ratio(
            behavior_counts.get("convergence_correct", 0.0),
            behavior_counts.get("convergence_total", 0.0),
        ),
        "lifecycle_accuracy": safe_ratio(
            behavior_counts.get("lifecycle_correct", 0.0),
            behavior_counts.get("lifecycle_total", 0.0),
        ),
        "display_token_accuracy": safe_ratio(
            behavior_counts.get("display_token_correct", 0.0),
            behavior_counts.get("display_token_total", 0.0),
        ),
        "materialized_display_token_accuracy": safe_ratio(
            behavior_counts.get("materialized_display_token_correct", 0.0),
            behavior_counts.get("materialized_display_token_total", 0.0),
        ),
        "materialized_display_exact_rate": safe_ratio(
            behavior_counts.get("materialized_display_exact", 0.0),
            behavior_counts.get("materialized_display_total", 0.0),
        ),
        "rollout_recovery_failure_rate": safe_ratio(
            behavior_counts.get("rollout_recovery_failures", 0.0),
            behavior_counts.get("rollout_transition_total", 0.0),
        ),
    }
    return {
        "mean_loss": float(aggregate[0] / aggregate[2]),
        "raw_mean_loss": float(aggregate[1] / aggregate[2]),
        "transitions": transition_count,
        "component_losses": component_losses,
        "behavior_counts": behavior_counts,
        "behavior_metrics": behavior_metrics,
    }


def _replace_checkpoint_alias(
    alias: Path,
    target: Path,
    *,
    target_is_directory: bool,
) -> None:
    if alias.is_symlink() or alias.is_file():
        alias.unlink(missing_ok=True)
    elif alias.exists():
        shutil.rmtree(alias)
    alias.symlink_to(target.name, target_is_directory=target_is_directory)


def _stage_a_needs_legacy_resume_repair(
    *,
    data_order_version: int,
    windows_seen_in_epoch: int,
) -> bool:
    """Whether a partial Stage A checkpoint used the pre-v2 under-filled padding order."""

    return windows_seen_in_epoch > 0 and data_order_version < 2


def _stage_a_completed_epoch_data_order_version(data_order_version: int) -> int:
    """Upgrade legacy ordering only after its in-flight epoch has finished."""

    return max(data_order_version, 5)


def _select_end_to_end_validation_examples(
    examples: tuple[TrajectoryExample, ...],
    limit: int,
) -> tuple[TrajectoryExample, ...]:
    """Pick a deterministic, family-diverse subset for real runtime validation."""

    # Conditional interventions have no autonomous runtime ground truth.
    examples = tuple(
        example for example in examples
        if not is_conditioned_thought_fixture(example.metadata)
    )
    if limit <= 0 or not examples:
        return ()
    selected: list[TrajectoryExample] = []
    selected_ids: set[str] = set()
    seen_groups: set[str] = set()
    for example in examples:
        group = str(
            example.metadata.get("family")
            or example.metadata.get("semantic_task_id")
            or example.example_id
        )
        if group in seen_groups:
            continue
        seen_groups.add(group)
        selected.append(example)
        selected_ids.add(example.example_id)
        if len(selected) >= limit:
            return tuple(selected)
    for example in examples:
        if example.example_id in selected_ids:
            continue
        selected.append(example)
        if len(selected) >= limit:
            break
    return tuple(selected)


def _estimate_stage_a_full_activation_bytes(
    *,
    batch_size: int,
    sequence_tokens: int,
    layer_count: int,
    hidden_size: int,
    intermediate_size: int,
    element_size: int,
) -> int:
    if min(
        batch_size,
        sequence_tokens,
        layer_count,
        hidden_size,
        intermediate_size,
        element_size,
    ) <= 0:
        raise ValueError("Stage A activation-estimate dimensions must be positive")
    values_per_token_layer = 6 * hidden_size + 3 * intermediate_size
    return (
        batch_size
        * sequence_tokens
        * layer_count
        * values_per_token_layer
        * element_size
    )


def _train_stage_a(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    from cid.language_mix import mixed_dataset_identity, prepare_language_mix
    from cid.model import (
        CIDTrainer,
        CIDTrainerConfig,
        CIDTrainerState,
        CIDTrainProgress,
        ILLaDACIDAdapter,
        ILLaDACIDConfig,
        ILLaDATrajectoryTensorizer,
        balance_rollout_windows_by_semantic_task,
        load_cid_adapter_checkpoint,
        load_cid_adapter_from_pretrained,
        shard_rollout_windows,
        stage_a_adamw_parameter_groups,
        stage_a_gradient_accumulation_steps,
        stage_b_consumed_windows_by_bucket,
        trajectory_rollout_windows,
        wrap_stage_a_ddp,
        wrap_stage_a_frozen_shard,
    )
    from cid.model.benchmark import run_neural_benchmark_case
    from cid.model.encoding import ILLaDATextEncoder
    from cid.model.loading import load_cid_tokenizer

    if args.thought_capacity != 128:
        raise ValueError("CID v1 Stage A requires --thought-capacity 128")
    if args.dtype == "fp16":
        raise ValueError(
            "Stage A training does not support --dtype fp16 without loss scaling; use bf16"
        )
    dtype = {
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.dtype]
    adapter_config = ILLaDACIDConfig(
        max_thought_slots=args.thought_capacity,
        max_display_tokens=args.max_display_tokens,
        display_canvas_tokens=args.display_canvas_tokens,
        semantic_head_version=2,
        backbone_protocol=args.backbone_protocol,
        interaction_architecture=args.interaction_architecture,
        thought_tokens=getattr(args, "thought_tokens", 0),
        ordered_preserve_backbone_dtype=getattr(args, "ordered_preserve_backbone_dtype", False),
        display_initialization=args.display_initialization,
        identity_initial_mask_tokens=args.identity_initial_mask_tokens,
    )
    dataset_manifest = inspect_dataset(args.data)
    mix_data = getattr(args, "language_sft_data", None)
    mix_fraction = float(getattr(args, "language_sft_token_fraction", 0.2))
    mix_prompt_cap = int(getattr(args, "language_sft_max_prompt_tokens", 1024))
    combined_dataset_sha256, _language_manifest = mixed_dataset_identity(
        dataset_manifest.sha256, mix_data,
        token_fraction=mix_fraction, max_prompt_tokens=mix_prompt_cap,
        max_display_tokens=args.max_display_tokens, model_identity=args.model,
        sampling_seed=args.seed, rollout_horizon=args.rollout_horizon,
        max_examples=args.max_examples,
    )
    validate_neural_training_contract(
        dataset_manifest,
        max_argument_slots=adapter_config.max_argument_slots,
        max_need_slots=adapter_config.max_need_slots,
    )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = resolve_torch_device_type(torch, args.device)
    configure_torch_accelerator(torch, device_type, local_rank)
    if distributed:
        dist.init_process_group(backend=distributed_backend(device_type))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = (
            f"{device_type}:{local_rank}"
            if device_type in {"cuda", "npu"}
            else "cpu"
        )
    else:
        device = device_type

    if args.target_global_batch_size is not None and args.target_global_batch_size <= 0:
        raise ValueError("--target-global-batch-size must be positive")
    if args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient-accumulation-steps must be positive")
    gradient_accumulation_steps = stage_a_gradient_accumulation_steps(
        world_size=world_size,
        micro_batch_size=args.micro_batch_size,
        target_global_batch_size=args.target_global_batch_size,
        explicit_steps=args.gradient_accumulation_steps,
    )
    effective_batch = args.micro_batch_size * gradient_accumulation_steps * world_size

    try:
        def load_adapter() -> ILLaDACIDAdapter:
            model = load_cid_adapter_from_pretrained(
                args.model,
                config=adapter_config,
                freeze_backbone=True,
                torch_dtype=dtype,
            )
            # Stage A freezes the low-precision backbone, so keep only the trainable
            # CID modules in FP32. Autocast below preserves low-precision compute while
            # AdamW updates and moments remain FP32 instead of being quantized away.
            model.set_cid_modules_dtype(torch.float32)
            if args.init_cid_checkpoint:
                # Cross-supervision-contract migrations are weight-only warm starts.
                # Do not carry obsolete optimizer moments or partial-epoch gradients.
                load_cid_adapter_checkpoint(
                    model,
                    args.init_cid_checkpoint,
                    tokenizer=load_cid_tokenizer(args.model),
                    expected_semantic_pooling=args.semantic_pooling,
                    allow_ordered_warmstart=getattr(args, "warmstart_legacy_heads", False),
                )
            return model.to(device)

        adapter = None
        if distributed:
            for loading_rank in range(world_size):
                if rank == loading_rank:
                    adapter = load_adapter()
                dist.barrier()
        else:
            adapter = load_adapter()
        if adapter is None:
            raise RuntimeError("failed to load CID adapter on this training rank")
        if device_type == "npu":
            adapter.set_device_value_validation(False)
        selective_checkpoint_fraction: float | None = None
        if args.gradient_checkpointing:
            selective_requested = (
                args.selective_checkpoint_fraction is not None
                or args.selective_checkpoint_memory_budget_gib is not None
            )
            if selective_requested:
                if (
                    args.selective_checkpoint_fraction is not None
                    and args.selective_checkpoint_memory_budget_gib is not None
                ):
                    raise ValueError(
                        "set only one of --selective-checkpoint-fraction and "
                        "--selective-checkpoint-memory-budget-gib"
                    )
                from cid.model.native_engine import native_engine

                engine = native_engine(capability="SelectiveCheckpointController")
                if engine is None:
                    raise RuntimeError("selective checkpointing requires cid-engine support")
                if args.selective_checkpoint_fraction is not None:
                    selective_checkpoint_fraction = float(args.selective_checkpoint_fraction)
                    if not 0.0 <= selective_checkpoint_fraction <= 1.0:
                        raise ValueError("--selective-checkpoint-fraction must be in [0, 1]")
                else:
                    if args.selective_checkpoint_memory_budget_gib <= 0:
                        raise ValueError(
                            "--selective-checkpoint-memory-budget-gib must be positive"
                        )
                    if args.selective_checkpoint_prompt_tokens <= 0:
                        raise ValueError("--selective-checkpoint-prompt-tokens must be positive")
                    decoder = adapter.hidden_backbone()
                    layers = getattr(decoder, "layers", None)
                    if layers is None or len(layers) == 0:
                        raise RuntimeError(
                            "selective checkpointing requires transformer decoder layers"
                        )
                    hidden_size = int(adapter.backbone.config.hidden_size)
                    intermediate_size = int(
                        getattr(adapter.backbone.config, "intermediate_size", 4 * hidden_size)
                    )
                    estimated_sequence_tokens = min(
                        adapter.max_position_embeddings,
                        args.thought_capacity
                        + args.max_display_tokens
                        + args.selective_checkpoint_prompt_tokens,
                    )
                    physical_batch = args.physical_micro_batch_size or args.micro_batch_size
                    full_activation_bytes = _estimate_stage_a_full_activation_bytes(
                        batch_size=physical_batch,
                        sequence_tokens=estimated_sequence_tokens,
                        layer_count=len(layers),
                        hidden_size=hidden_size,
                        intermediate_size=intermediate_size,
                        element_size=torch.empty((), dtype=dtype).element_size(),
                    )
                    selective_checkpoint_fraction = engine.checkpoint_fraction_for_budget(
                        full_activation_bytes=full_activation_bytes,
                        available_activation_bytes=int(
                            args.selective_checkpoint_memory_budget_gib * 1024**3
                        ),
                    )
                adapter.set_gradient_checkpointing(False)
                layers = getattr(adapter.hidden_backbone(), "layers", None)
                if layers is None or len(layers) == 0:
                    raise RuntimeError("selective checkpointing requires transformer layers")
                adapter._cid_selective_checkpoint_controller = (
                    engine.SelectiveCheckpointController(
                        layers, checkpoint_fraction=selective_checkpoint_fraction
                    )
                )
            else:
                adapter.set_gradient_checkpointing(True)
        if args.attention_query_chunk_size is not None:
            if args.attention_query_chunk_size <= 0:
                raise ValueError("--attention-query-chunk-size must be positive")
            adapter.set_attention_query_chunk_size(args.attention_query_chunk_size)
        if args.mlp_chunk_size is not None:
            if args.mlp_chunk_size <= 0:
                raise ValueError("--mlp-chunk-size must be positive")
            adapter.set_mlp_chunk_size(
                args.mlp_chunk_size, min_tokens=args.mlp_chunk_min_tokens
            )
        elif args.mlp_chunk_min_tokens:
            raise ValueError("--mlp-chunk-min-tokens requires --mlp-chunk-size")
        if args.norm_chunk_size is not None:
            if args.norm_chunk_size <= 0:
                raise ValueError("--norm-chunk-size must be positive")
            adapter.set_norm_chunk_size(args.norm_chunk_size)
        grouped_moe_layers = adapter.pack_frozen_moe_experts()

        tokenizer = load_cid_tokenizer(args.model)
        text_encoder = ILLaDATextEncoder(
            adapter, tokenizer, pooling_mode=args.semantic_pooling
        )
        tensorizer = ILLaDATrajectoryTensorizer(
            adapter, tokenizer, text_encoder=text_encoder
        )
        if args.frozen_backbone_sharding:
            if not distributed:
                raise ValueError("--frozen-backbone-sharding requires distributed Stage A")
            if device_type != "cuda":
                raise ValueError("--frozen-backbone-sharding is currently supported only on CUDA")
            forward_model = wrap_stage_a_frozen_shard(
                adapter,
                device_id=torch.device(device),
                compute_dtype=dtype,
                aggressive_prefetch=True,
            )
        else:
            forward_model = (
                wrap_stage_a_ddp(
                    adapter,
                    device_ids=(
                        [local_rank]
                        if str(device).split(":", 1)[0] in {"cuda", "npu"}
                        else None
                    ),
                )
                if distributed
                else adapter
            )
        if dtype is not torch.float32:
            forward_model = wrap_torch_autocast(
                torch,
                forward_model,
                device_type=device_type,
                dtype=dtype,
            )
        stage_a_optimizer_groups = stage_a_adamw_parameter_groups(
            adapter,
            weight_decay=args.weight_decay,
        )
        if args.zero_redundancy_optimizer and distributed:
            from torch.distributed.optim import ZeroRedundancyOptimizer

            stage_a_optimizer = ZeroRedundancyOptimizer(
                stage_a_optimizer_groups,
                optimizer_class=torch.optim.AdamW,
                lr=args.learning_rate,
                weight_decay=0.0,
                fused=device_type == "cuda",
            )
        else:
            stage_a_optimizer = torch.optim.AdamW(
                stage_a_optimizer_groups,
                lr=args.learning_rate,
                weight_decay=0.0,
                fused=device_type == "cuda",
            )
        trainer = CIDTrainer(
            adapter,
            tensorizer,
            CIDTrainerConfig(
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                micro_batch_size=args.micro_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_grad_norm=args.max_grad_norm,
                warmup_steps=args.warmup_steps,
                lr_decay_steps=args.lr_decay_steps,
                min_learning_rate_ratio=args.min_learning_rate_ratio,
                timestep_min=args.timestep_min,
                timestep_max=args.timestep_max,
                rollout_horizon=args.rollout_horizon,
                rollout_allocation_threshold=args.rollout_allocation_threshold,
                rollout_max_allocations_per_step=args.rollout_max_allocations_per_step,
                rollout_display_repetition_score_multiplier=(
                    args.rollout_display_repetition_score_multiplier
                ),
                teacher_forcing_epochs=args.teacher_forcing_epochs,
                rollout_ramp_epochs=args.rollout_ramp_epochs,
                semantic_pooling=args.semantic_pooling,
                seed=args.seed,
            ),
            optimizer=stage_a_optimizer,
            forward_model=forward_model,
            cpu_gradient_stash_threshold_tokens=args.cpu_gradient_stash_threshold_tokens,
            stage_a_activation_offload_threshold_tokens=(
                args.stage_a_activation_offload_threshold_tokens
            ),
            stage_a_activation_offload_budget_bytes=(
                None
                if args.stage_a_activation_offload_budget_gib is None
                else int(args.stage_a_activation_offload_budget_gib * 1024**3)
            ),
            stage_a_activation_offload_prefetch_depth=(
                args.stage_a_activation_offload_prefetch_depth
            ),
            stage_a_small_tensor_offload_threshold_tokens=(
                args.stage_a_small_tensor_offload_threshold_tokens
            ),
            stage_a_small_tensor_offload_min_bytes=(
                args.stage_a_small_tensor_offload_kib * 1024
            ),
            stage_a_async_activation_offload=args.stage_a_async_activation_offload,
            stage_a_async_gradient_reduction=args.stage_a_async_gradient_reduction,
            flatten_teacher_forcing_horizon=args.flatten_teacher_forcing_horizon,
        )
        def zro_optimizer_shard_path(checkpoint: Path, shard_rank: int) -> Path:
            return checkpoint.with_name(
                f"{checkpoint.stem}.optimizer-rank-{shard_rank:04d}{checkpoint.suffix}"
            )

        def stage_a_rng_shard_path(checkpoint: Path, shard_rank: int) -> Path:
            return checkpoint.with_name(
                f"{checkpoint.stem}.rng-rank-{shard_rank:04d}{checkpoint.suffix}"
            )

        def save_stage_a_checkpoint(
            checkpoint: Path,
            *,
            epoch_progress: dict[str, object] | None = None,
        ) -> None:
            trainer.prepare_checkpoint()
            if args.zero_redundancy_optimizer and distributed:
                optimizer_shard = zro_optimizer_shard_path(checkpoint, rank)
                optimizer_shard.parent.mkdir(parents=True, exist_ok=True)
                optimizer_temporary = optimizer_shard.with_name(
                    f".{optimizer_shard.name}.tmp"
                )
                torch.save(stage_a_optimizer.optim.state_dict(), optimizer_temporary)
                optimizer_temporary.replace(optimizer_shard)
                dist.barrier()
            if distributed:
                rng_shard = stage_a_rng_shard_path(checkpoint, rank)
                rng_temporary = rng_shard.with_name(f".{rng_shard.name}.tmp")
                torch.save(trainer.local_rng_state(), rng_temporary)
                rng_temporary.replace(rng_shard)
                dist.barrier()
            if rank == 0:
                trainer.save_checkpoint(
                    checkpoint,
                    dataset_sha256=combined_dataset_sha256,
                    include_optimizer_state=not (
                        args.zero_redundancy_optimizer and distributed
                    ),
                    epoch_progress=epoch_progress,
                )
            if distributed:
                dist.barrier()

        loaded_checkpoint_metadata = None
        if args.resume:
            loaded_checkpoint_metadata = trainer.load_checkpoint(
                args.resume,
                expected_dataset_sha256=combined_dataset_sha256,
                allow_partial_world_size_change=True,
            )
            if args.zero_redundancy_optimizer and distributed:
                optimizer_shard = zro_optimizer_shard_path(Path(args.resume), rank)
                if not optimizer_shard.exists():
                    raise FileNotFoundError(
                        f"missing Stage A optimizer shard for rank {rank}: {optimizer_shard}"
                    )
                local_state = torch.load(optimizer_shard, map_location="cpu", weights_only=False)
                stage_a_optimizer.optim.load_state_dict(local_state)
                for exposed, local in zip(
                    stage_a_optimizer.param_groups,
                    stage_a_optimizer.optim.param_groups,
                    strict=True,
                ):
                    for key, value in local.items():
                        if key != "params":
                            exposed[key] = value
        saved_world_size = (
            int(loaded_checkpoint_metadata["world_size"])
            if loaded_checkpoint_metadata is not None
            and loaded_checkpoint_metadata.get("world_size") is not None
            else world_size
        )
        world_size_changed = saved_world_size != world_size
        saved_partial_windows = (
            int(
                loaded_checkpoint_metadata["trainer_state"].get(
                    "rollout_windows_seen_in_epoch", 0
                )
            )
            if loaded_checkpoint_metadata is not None
            else 0
        )
        resume_epoch_progress = (
            loaded_checkpoint_metadata.get("epoch_progress")
            if loaded_checkpoint_metadata is not None
            else None
        )
        if distributed:
            if args.resume and not world_size_changed:
                rng_shard = stage_a_rng_shard_path(Path(args.resume), rank)
                if not rng_shard.exists():
                    raise FileNotFoundError(
                        f"missing Stage A RNG shard for rank {rank}: {rng_shard}"
                    )
                trainer.restore_local_rng_state(
                    torch.load(rng_shard, map_location="cpu", weights_only=False)
                )
            else:
                trainer.reseed(args.seed + rank + trainer.state.transitions_seen * 104729)
        if trainer.state.rollout_windows_seen_in_epoch == 0 and not (
            world_size_changed and saved_partial_windows
        ):
            trainer.data_order_version = max(trainer.data_order_version, 5)

        examples, validation_examples = _index_train_and_load_validation_examples(
            args.data,
            validation_data_path=args.validation_data,
            max_examples=args.max_examples,
            max_validation_examples=args.max_validation_examples,
        )
        windows = balance_rollout_windows_by_semantic_task(
            trajectory_rollout_windows(examples, max_horizon=args.rollout_horizon)
        )
        language_plan = None
        if mix_data:
            language_plan = prepare_language_mix(
                windows, mix_data, tokenizer,
                token_fraction=mix_fraction, max_prompt_tokens=mix_prompt_cap,
                max_display_tokens=args.max_display_tokens, seed=args.seed,
                backbone_protocol=args.backbone_protocol,
                cid_data_path=args.data, cid_sha256=dataset_manifest.sha256,
            )
            windows, mixed_report = language_plan.for_epoch(1)
            if rank == 0:
                print("language_sft " + json.dumps(mixed_report, sort_keys=True), flush=True)
        if not windows:
            raise ValueError("training data contains no adjacent thought transitions")
        validation_windows = balance_rollout_windows_by_semantic_task(
            trajectory_rollout_windows(
                validation_examples,
                max_horizon=args.rollout_horizon,
            )
        )
        transition_count_total = sum(len(window.source_steps) for window in windows)
        validation_transition_count_total = sum(
            len(window.source_steps) for window in validation_windows
        )
        local_validation_windows = (
            shard_rollout_windows(
                validation_windows,
                world_size=world_size,
                rank=rank,
                seed=args.seed,
                epoch=0,
                shuffle=False,
                micro_batch_size=args.micro_batch_size,
                portable_bucket_order=True,
            )
            if validation_windows
            else ()
        )
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = (
            output_dir / f"train_metrics.rank-{rank:04d}.jsonl"
            if distributed
            else output_dir / "train_metrics.jsonl"
        )
        rank_zero_metrics_path = output_dir / "train_metrics.jsonl"
        validation_metrics_path = output_dir / "validation_metrics.jsonl"
        runtime_validation_metrics_path = output_dir / "runtime_validation_metrics.jsonl"
        if args.log_every_steps <= 0:
            raise ValueError("--log-every-steps must be positive")
        if args.checkpoint_every_steps <= 0:
            raise ValueError("--checkpoint-every-steps must be positive")
        if args.physical_micro_batch_size is not None and args.physical_micro_batch_size <= 0:
            raise ValueError("--physical-micro-batch-size must be positive")
        if args.runtime_validation_examples < 0:
            raise ValueError("--runtime-validation-examples must be non-negative")
        if args.runtime_validation_max_steps <= 0:
            raise ValueError("--runtime-validation-max-steps must be positive")
        if args.runtime_validation_max_wall_time_s <= 0:
            raise ValueError("--runtime-validation-max-wall-time-s must be positive")
        runtime_validation_examples = _select_end_to_end_validation_examples(
            validation_examples,
            args.runtime_validation_examples,
        )
        trainable = sum(
            parameter.numel() for parameter in adapter.parameters() if parameter.requires_grad
        )
        checkpoint_fraction_label: str | float = (
            "legacy-full"
            if args.gradient_checkpointing and selective_checkpoint_fraction is None
            else selective_checkpoint_fraction or 0.0
        )
        if rank == 0:
            print(
                f"device={device} world_size={world_size} dtype={args.dtype} "
                f"examples={len(examples)} transitions={transition_count_total} "
                f"validation_examples={len(validation_examples)} "
                f"validation_transitions={validation_transition_count_total} "
                f"trainable_parameters={trainable} effective_batch={effective_batch} "
                f"target_global_batch={args.target_global_batch_size or 'legacy'} "
                f"grad_accum={gradient_accumulation_steps} "
                f"physical_micro_batch={args.physical_micro_batch_size or args.micro_batch_size} "
                f"checkpoint_fraction={checkpoint_fraction_label} "
                f"grouped_moe_layers={grouped_moe_layers}"
            )

        first_epoch = trainer.state.epochs_completed + 1
        run_started = time.monotonic()
        next_checkpoint_step = (
            trainer.state.optimizer_steps // args.checkpoint_every_steps + 1
        ) * args.checkpoint_every_steps
        for epoch in range(first_epoch, args.epochs + 1):
            if language_plan is not None:
                windows, mixed_report = language_plan.for_epoch(epoch)
                if rank == 0:
                    print(
                        "language_sft " + json.dumps(mixed_report, sort_keys=True),
                        flush=True,
                    )
            epoch_base_consumed: dict[str, int] = {}
            if epoch == first_epoch and args.resume:
                if resume_epoch_progress is not None:
                    if int(resume_epoch_progress.get("epoch", epoch)) != epoch:
                        raise ValueError(
                            "Stage A checkpoint epoch cursor does not match trainer state"
                        )
                    cursor_name = (
                        "consumed_by_bucket"
                        if world_size_changed
                        else "base_consumed_by_bucket"
                    )
                    epoch_base_consumed = {
                        str(key): int(value)
                        for key, value in resume_epoch_progress.get(
                            cursor_name, {}
                        ).items()
                    }
                elif world_size_changed and saved_partial_windows:
                    if trainer.data_order_version < 4:
                        raise ValueError(
                            "cross-world-size Stage A mid-epoch resume requires "
                            "data-order v4 or newer"
                        )
                    saved_epoch_shard = shard_rollout_windows(
                        windows,
                        world_size=saved_world_size,
                        rank=0,
                        seed=args.seed,
                        epoch=epoch,
                        shuffle=not args.no_shuffle,
                        micro_batch_size=args.micro_batch_size,
                        length_aware=trainer.data_order_version >= 2,
                        zero_gradient_padding=trainer.data_order_version >= 3,
                        portable_bucket_order=trainer.data_order_version >= 4,
                        balanced_bucket_order=trainer.data_order_version >= 5,
                    )
                    epoch_base_consumed = stage_b_consumed_windows_by_bucket(
                        windows,
                        saved_epoch_shard,
                        local_windows_seen=saved_partial_windows,
                        world_size=saved_world_size,
                    )
            legacy_partial_resume = bool(
                args.resume
                and epoch == first_epoch
                and _stage_a_needs_legacy_resume_repair(
                    data_order_version=trainer.data_order_version,
                    windows_seen_in_epoch=trainer.state.rollout_windows_seen_in_epoch,
                )
            )
            epoch_shard = shard_rollout_windows(
                windows,
                world_size=world_size,
                rank=rank,
                seed=args.seed,
                epoch=epoch,
                shuffle=not args.no_shuffle,
                micro_batch_size=args.micro_batch_size,
                consumed_windows_by_bucket=epoch_base_consumed,
                legacy_resume_padding=legacy_partial_resume,
                length_aware=trainer.data_order_version >= 2,
                zero_gradient_padding=trainer.data_order_version >= 3,
                portable_bucket_order=trainer.data_order_version >= 4,
                balanced_bucket_order=trainer.data_order_version >= 5,
            )
            local_windows = epoch_shard
            total_local_windows = len(local_windows)
            resumed_windows = trainer.state.rollout_windows_seen_in_epoch
            if world_size_changed and rank == 0 and epoch == first_epoch:
                print(
                    f"elastic-resume stage=A old_world_size={saved_world_size} "
                    f"new_world_size={world_size} optimizer_steps={trainer.state.optimizer_steps}",
                    flush=True,
                )
            if legacy_partial_resume and distributed and metrics_path.exists():
                rank_cursor = None
                with metrics_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if (
                            int(record.get("epoch", -1)) == epoch
                            and int(record.get("optimizer_steps", -1))
                            == trainer.state.optimizer_steps
                        ):
                            rank_cursor = int(record["windows_seen_in_epoch"])
                if rank_cursor is not None and rank_cursor != resumed_windows:
                    resumed_windows = rank_cursor
                    trainer.state = CIDTrainerState(
                        transitions_seen=trainer.state.transitions_seen,
                        optimizer_steps=trainer.state.optimizer_steps,
                        epochs_completed=trainer.state.epochs_completed,
                        rollout_windows_seen_in_epoch=resumed_windows,
                    )
            if resumed_windows:
                if resumed_windows >= total_local_windows:
                    raise ValueError(
                        "checkpoint rollout position is outside the current epoch shard"
                    )
                local_windows = local_windows[resumed_windows:]
                if legacy_partial_resume and distributed:
                    # Legacy Stage-A padding could leave some ranks one micro-batch
                    # further ahead than others at a checkpoint.  The repaired shard
                    # lengths are equal, but the rank-local cursors intentionally
                    # preserve that historical offset.  Pad only the *remaining*
                    # continuation so every rank executes the same number and sizes of
                    # DDP backward calls; otherwise the shorter ranks enter the epoch
                    # barrier while the longer ranks are still reducing gradients.
                    remaining = torch.tensor(
                        [len(local_windows)], device=device, dtype=torch.int64
                    )
                    dist.all_reduce(remaining, op=dist.ReduceOp.MAX)
                    target_remaining = int(remaining.item())
                    missing = target_remaining - len(local_windows)
                    if missing:
                        repair_source = local_windows
                        if not repair_source:
                            raise RuntimeError(
                                "cannot repair an empty legacy Stage-A resume shard"
                            )
                        local_windows = local_windows + tuple(
                            repair_source[index % len(repair_source)]
                            for index in range(missing)
                        )
                        total_local_windows = resumed_windows + len(local_windows)
                if rank == 0:
                    print(
                        f"resume epoch={epoch} optimizer_steps={trainer.state.optimizer_steps} "
                        f"windows_seen={resumed_windows}/{total_local_windows}",
                        flush=True,
                    )
            # Preserve deterministic indexed rollout order; materialize only
            # the current microbatch to prevent multi-rank host-memory OOM.
            rollout_probability = trainer.rollout_probability()

            def report_progress(
                progress: CIDTrainProgress,
                *,
                current_epoch: int = epoch,
                current_rollout_probability: float = rollout_probability,
                current_total_windows: int = total_local_windows,
                current_epoch_shard=epoch_shard,
                current_base_consumed=epoch_base_consumed,
                current_epoch_windows=windows,
            ) -> None:
                nonlocal next_checkpoint_step
                interval_transitions = progress.transitions
                mean_loss = progress.mean_loss
                raw_mean_loss = progress.raw_mean_loss
                windows_seen = progress.rollout_windows_seen_in_epoch
                record = {
                    "timestamp": time.time(),
                    "elapsed_seconds": time.monotonic() - run_started,
                    "epoch": current_epoch,
                    "rank": rank,
                    "world_size": world_size,
                    "aggregation": "local_rank",
                    "optimizer_steps": progress.optimizer_steps,
                    "interval_transitions": interval_transitions,
                    "mean_loss": mean_loss,
                    "weighted_mean_loss": mean_loss,
                    "raw_mean_loss": raw_mean_loss,
                    "component_losses": progress.component_mean_losses,
                    "learning_rate": progress.learning_rate,
                    "rollout_probability": current_rollout_probability,
                    "windows_seen_in_epoch": windows_seen,
                    "windows_total_in_epoch": current_total_windows,
                }
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                if rank == 0:
                    if distributed:
                        with rank_zero_metrics_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, sort_keys=True) + "\n")
                    print(
                        f"progress epoch={current_epoch} "
                        f"optimizer_steps={progress.optimizer_steps} "
                        f"raw_loss={raw_mean_loss:.6f} weighted_loss={mean_loss:.6f} "
                        f"lr={progress.learning_rate:.6g} "
                        f"windows={windows_seen}/{current_total_windows}",
                        flush=True,
                    )

                checkpoint_due = progress.optimizer_steps >= next_checkpoint_step
                if checkpoint_due and windows_seen < current_total_windows:
                    # Every rank reaches this callback at the same optimizer step.  Stage A
                    # can still have locally accumulated DDP gradients at this point, so all
                    # ranks must join their synchronization before rank 0 alone serializes
                    # the checkpoint.  Otherwise rank 0 enters gradient all-reduces while
                    # its peers advance to different collectives and NCCL sequences diverge.
                    checkpoint = output_dir / "stage-a-latest.pt"
                    consumed_by_bucket = stage_b_consumed_windows_by_bucket(
                        current_epoch_windows,
                        current_epoch_shard,
                        local_windows_seen=progress.rollout_windows_seen_in_epoch,
                        world_size=world_size,
                        base_consumed_by_bucket=current_base_consumed,
                    )
                    save_stage_a_checkpoint(
                        checkpoint,
                        epoch_progress={
                            "epoch": current_epoch,
                            "base_consumed_by_bucket": current_base_consumed,
                            "consumed_by_bucket": consumed_by_bucket,
                        },
                    )
                    if rank == 0:
                        print(
                            f"checkpoint optimizer_steps={progress.optimizer_steps} "
                            f"path={checkpoint}",
                            flush=True,
                        )
                    while next_checkpoint_step <= progress.optimizer_steps:
                        next_checkpoint_step += args.checkpoint_every_steps

            report = trainer.train_rollout_windows(
                local_windows,
                epochs=1,
                shuffle=False,
                preserve_order=True,
                physical_micro_batch_size=args.physical_micro_batch_size,
                progress_every_optimizer_steps=args.log_every_steps,
                progress_callback=report_progress,
                indexed_data_path=args.data,
            )

            transition_count = report.transitions
            mean_loss = report.mean_loss
            raw_mean_loss = report.raw_mean_loss

            checkpoint = output_dir / f"stage-a-epoch-{epoch:04d}.pt"
            trainer.data_order_version = _stage_a_completed_epoch_data_order_version(
                trainer.data_order_version
            )
            save_stage_a_checkpoint(checkpoint)
            step_alias = output_dir / f"stage-a-step-{trainer.state.optimizer_steps:08d}.pt"
            if rank == 0:
                _replace_checkpoint_alias(
                    step_alias, checkpoint, target_is_directory=False
                )
                _replace_checkpoint_alias(
                    output_dir / "stage-a-latest.pt",
                    checkpoint,
                    target_is_directory=False,
                )
            if args.zero_redundancy_optimizer and distributed:
                epoch_shard = zro_optimizer_shard_path(checkpoint, rank)
                step_shard_alias = zro_optimizer_shard_path(step_alias, rank)
                latest_shard_alias = zro_optimizer_shard_path(
                    output_dir / "stage-a-latest.pt", rank
                )
                _replace_checkpoint_alias(
                    step_shard_alias, epoch_shard, target_is_directory=False
                )
                _replace_checkpoint_alias(
                    latest_shard_alias, epoch_shard, target_is_directory=False
                )
            if distributed:
                dist.barrier()

            validation_mean_loss = None
            if local_validation_windows:
                teacher_forced_report = trainer.evaluate_rollout_windows(
                    local_validation_windows,
                    seed=args.seed + 1_000_003,
                    rollout_probability=0.0,
                )
                teacher_forced = _aggregate_validation_report(
                    teacher_forced_report,
                    torch_module=torch,
                    dist_module=dist,
                    device=device,
                    device_type=device_type,
                    distributed=distributed,
                )
                free_rollout_report = trainer.evaluate_rollout_windows(
                    local_validation_windows,
                    seed=args.seed + 1_000_003,
                    rollout_probability=1.0,
                )
                free_rollout = _aggregate_validation_report(
                    free_rollout_report,
                    torch_module=torch,
                    dist_module=dist,
                    device=device,
                    device_type=device_type,
                    distributed=distributed,
                )
                validation_mean_loss = float(teacher_forced["mean_loss"])
                validation_raw_mean_loss = float(teacher_forced["raw_mean_loss"])
                validation_transitions = int(teacher_forced["transitions"])
                runtime_validation = None
                if distributed:
                    dist.barrier()
                if rank == 0 and runtime_validation_examples:
                    was_training = adapter.training
                    adapter.eval()
                    runtime_forward_model = (
                        adapter
                        if dtype is torch.float32
                        else wrap_torch_autocast(
                            torch,
                            adapter,
                            device_type=device_type,
                            dtype=dtype,
                        )
                    )
                    runtime_forward_model.eval()

                    async def run_runtime_validation_cases(
                        runtime_forward_model=runtime_forward_model,
                    ):
                        results = []
                        runtime_config = RuntimeConfig(
                            max_steps=args.runtime_validation_max_steps,
                            max_wall_time_s=args.runtime_validation_max_wall_time_s,
                            trace_display=True,
                        )
                        for example in runtime_validation_examples:
                            results.append(
                                await run_neural_benchmark_case(
                                    adapter,
                                    tokenizer,
                                    example,
                                    text_encoder=text_encoder,
                                    forward_model=runtime_forward_model,
                                    seed_teacher_state=False,
                                    denoising_steps=trainer.config.rollout_denoising_steps,
                                    runtime_config=runtime_config,
                                )
                            )
                        return tuple(results)

                    try:
                        runtime_results = asyncio.run(run_runtime_validation_cases())
                    finally:
                        adapter.train(was_training)
                    runtime_summary = summarize_evaluations(
                        tuple(result.evaluation for result in runtime_results)
                    )
                    runtime_validation = {
                        "examples": len(runtime_results),
                        "max_steps": args.runtime_validation_max_steps,
                        "max_wall_time_s": args.runtime_validation_max_wall_time_s,
                        "metrics": asdict(runtime_summary),
                    }
                    with runtime_validation_metrics_path.open("a", encoding="utf-8") as handle:
                        for example, result in zip(
                            runtime_validation_examples,
                            runtime_results,
                            strict=True,
                        ):
                            evaluation = result.evaluation
                            handle.write(
                                json.dumps(
                                    {
                                        "timestamp": time.time(),
                                        "epoch": epoch,
                                        "optimizer_steps": trainer.state.optimizer_steps,
                                        "example_id": example.example_id,
                                        "family": example.metadata.get("family"),
                                        "target_display": example.target_display,
                                        "final_text": result.final_text,
                                        "runtime_steps": result.runtime_steps,
                                        "trace_events": list(result.trace_events),
                                        "converged": evaluation.converged,
                                        "exact_display": evaluation.exact_display,
                                        "observation_coverage": evaluation.observation_coverage,
                                        "expected_observations": evaluation.expected_observations,
                                        "observed_work_items": evaluation.observed_work_items,
                                        "missing_observations": evaluation.missing_observations,
                                    },
                                    ensure_ascii=False,
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                    print(
                        f"runtime_validation epoch={epoch} tasks={runtime_summary.tasks} "
                        f"exact={runtime_summary.exact_display_accuracy:.4f} "
                        f"converged={runtime_summary.convergence_rate:.4f} "
                        f"coverage={runtime_summary.observation_coverage:.4f}",
                        flush=True,
                    )
                if distributed:
                    dist.barrier()
                if rank == 0:
                    validation_record = {
                        "timestamp": time.time(),
                        "elapsed_seconds": time.monotonic() - run_started,
                        "epoch": epoch,
                        "optimizer_steps": trainer.state.optimizer_steps,
                        "validation_examples": len(validation_examples),
                        "validation_transitions": validation_transitions,
                        "validation_mean_loss": validation_mean_loss,
                        "validation_raw_mean_loss": validation_raw_mean_loss,
                        "validation_seed": args.seed + 1_000_003,
                        "objective": "teacher_forced_and_free_rollout_fixed_noise",
                        "metric_scope": "per_transition_head_diagnostics",
                        "teacher_forced": teacher_forced,
                        "free_rollout": free_rollout,
                        "end_to_end_runtime": runtime_validation,
                        "checkpoint": str(checkpoint),
                    }
                    with validation_metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(validation_record, sort_keys=True) + "\n")

            if rank == 0:
                validation_text = (
                    "disabled"
                    if validation_mean_loss is None
                    else f"{validation_mean_loss:.6f}"
                )
                print(
                    f"epoch={epoch} transitions={transition_count} "
                    f"optimizer_steps={trainer.state.optimizer_steps} raw_loss={raw_mean_loss:.6f} "
                    f"weighted_loss={mean_loss:.6f} validation_loss={validation_text} "
                    f"rollout_probability={rollout_probability:.3f} checkpoint={checkpoint}",
                    flush=True,
                )
    except BaseException as error:
        if distributed:
            _fail_distributed_rank(dist, error)
        raise
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def _stage_b_execution_target(
    requested_device: str,
    *,
    cuda_available: bool,
    npu_available: bool,
    world_size: int,
    local_rank: int,
    dtype: str,
    cpu_offload: bool,
    allow_single_cuda: bool = False,
) -> tuple[str, int | None, str]:
    """Resolve Stage B compute device and distributed backend."""
    if requested_device not in {"auto", "cuda", "npu", "cpu"}:
        raise ValueError(f"unsupported Stage B device {requested_device!r}")
    if world_size <= 0:
        raise ValueError("Stage B world size must be positive")
    if dtype != "bf16":
        raise ValueError(
            "Stage B training supports --dtype bf16 only; fp16 is disabled because loss "
            "scaling is not implemented"
        )

    if requested_device == "auto":
        device_type = "cuda" if cuda_available else "npu" if npu_available else "cpu"
    else:
        device_type = requested_device

    if device_type == "cuda" and not cuda_available:
        raise RuntimeError("Stage B was asked to use CUDA, but CUDA is unavailable")
    if device_type == "npu" and not npu_available:
        raise RuntimeError("Stage B was asked to use an Ascend NPU, but NPU is unavailable")

    if device_type == "cuda":
        if world_size < 3 and not (world_size == 1 and allow_single_cuda):
            raise RuntimeError(
                "Stage B CUDA full-parameter CID training requires at least three GPU ranks"
            )
        # A single local rank has no GPU peers. Gloo provides local collectives
        # and DCP coordination without a redundant NCCL/NVML communicator.
        backend = "gloo" if world_size == 1 else distributed_backend("cuda")
        return "cuda", local_rank, backend

    if device_type == "npu":
        if world_size in {2, 3}:
            raise RuntimeError(
                "Stage B NPU training supports one NPU rank for compact models or "
                "at least four NPU ranks for sharded large-model training"
            )
        if cpu_offload:
            raise ValueError("--fsdp-cpu-offload is not used by NPU Stage B training")
        return "npu", local_rank, distributed_backend("npu")

    if cpu_offload:
        raise ValueError("--fsdp-cpu-offload is only meaningful for CUDA Stage B training")
    return "cpu", None, distributed_backend("cpu")


def _init_stage_b_process_group(
    dist,
    *,
    backend: str,
    world_size: int,
    timeout_seconds: int | None = None,
) -> Path | None:
    """Initialize torch.distributed, allowing for slow checkpoint initialization."""
    if dist.is_initialized():
        return None
    init_timeout = None
    if timeout_seconds is not None:
        if timeout_seconds <= 0:
            raise ValueError("Stage B initialization timeout must be positive")
        from datetime import timedelta

        init_timeout = timedelta(seconds=timeout_seconds)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend=backend, timeout=init_timeout)
        return None
    if world_size != 1:
        raise RuntimeError("multi-rank Stage B must be launched with torchrun")

    rendezvous_dir = Path(tempfile.mkdtemp(prefix="cid-stage-b-rdzv-"))
    dist.init_process_group(
        backend=backend,
        init_method=f"file://{rendezvous_dir / 'init'}",
        rank=0,
        world_size=1,
        timeout=init_timeout,
    )
    return rendezvous_dir


@dataclass(frozen=True)
class _StageBPerformanceProfile:
    name: str
    micro_batch_size: int
    mlp_chunk_size: int
    norm_chunk_size: int
    gradient_checkpointing: bool


def _resolve_stage_b_performance_profile(
    *,
    model_type: str,
    device_type: str,
    accelerator_memory_bytes: int | None,
    cpu_offload: bool,
    micro_batch_size: int | None,
    mlp_chunk_size: int | None,
    norm_chunk_size: int | None,
    gradient_checkpointing: bool | None,
) -> _StageBPerformanceProfile:
    """Resolve Stage B throughput defaults while preserving the large-model safety path."""

    if accelerator_memory_bytes is not None and accelerator_memory_bytes <= 0:
        raise ValueError("accelerator memory must be positive when provided")

    high_memory_cuda = (
        device_type == "cuda"
        and not cpu_offload
        and accelerator_memory_bytes is not None
        and accelerator_memory_bytes >= 40 * 1024**3
    )
    compact_high_memory_cuda = model_type == "lfm2" and high_memory_cuda
    illada_high_memory_cuda = model_type == "illada" and high_memory_cuda
    if compact_high_memory_cuda:
        name = "compact-high-memory"
        default_micro_batch = 4
        default_mlp_chunk = 512
        default_norm_chunk = 1024
        default_gradient_checkpointing = False
    elif illada_high_memory_cuda:
        name = "illada-high-memory"
        default_micro_batch = 1
        default_mlp_chunk = 512
        default_norm_chunk = 1024
        default_gradient_checkpointing = True
    else:
        name = "memory-safe"
        default_micro_batch = 1
        default_mlp_chunk = 256
        default_norm_chunk = 256
        default_gradient_checkpointing = True

    resolved_micro_batch = default_micro_batch if micro_batch_size is None else micro_batch_size
    resolved_mlp_chunk = default_mlp_chunk if mlp_chunk_size is None else mlp_chunk_size
    resolved_norm_chunk = default_norm_chunk if norm_chunk_size is None else norm_chunk_size
    resolved_gradient_checkpointing = (
        default_gradient_checkpointing
        if gradient_checkpointing is None
        else gradient_checkpointing
    )
    if resolved_micro_batch <= 0:
        raise ValueError("--micro-batch-size must be positive")
    if resolved_mlp_chunk <= 0 or resolved_norm_chunk <= 0:
        raise ValueError("Stage B chunk sizes must be positive")
    return _StageBPerformanceProfile(
        name=name,
        micro_batch_size=resolved_micro_batch,
        mlp_chunk_size=resolved_mlp_chunk,
        norm_chunk_size=resolved_norm_chunk,
        gradient_checkpointing=resolved_gradient_checkpointing,
    )


def _train_stage_b(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    from cid.language_mix import mixed_dataset_identity, prepare_language_mix
    from cid.model import (
        CIDTrainer,
        CIDTrainerConfig,
        ILLaDACIDAdapter,
        ILLaDACIDConfig,
        ILLaDATrajectoryTensorizer,
        balance_rollout_windows_by_semantic_task,
        initialize_stage_b_from_fsdp_checkpoint,
        initialize_stage_b_from_fsdp_shards,
        load_cid_adapter_checkpoint,
        load_cid_adapter_from_pretrained,
        load_stage_b_checkpoint,
        save_stage_b_checkpoint,
        shard_rollout_windows,
        stage_b_adamw_parameter_groups,
        stage_b_consumed_windows_by_bucket,
        stage_b_gradient_accumulation_steps,
        stage_b_optimizer_steps_per_epoch,
        trajectory_rollout_windows,
        wrap_stage_b_fsdp,
    )
    from cid.model.encoding import ILLaDATextEncoder
    from cid.model.loading import backbone_model_type, load_cid_tokenizer

    if args.thought_capacity != 128:
        raise ValueError("CID v1 Stage B requires --thought-capacity 128")
    initializers = sum(
        bool(value)
        for value in (args.resume, args.init_cid_checkpoint, args.init_stage_b_checkpoint)
    )
    if initializers > 1:
        raise ValueError("Stage B resume and initialization options are mutually exclusive")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.micro_batch_size is not None and args.micro_batch_size <= 0:
        raise ValueError("--micro-batch-size must be positive")
    if args.target_global_batch_size <= 0:
        raise ValueError("--target-global-batch-size must be positive")
    if args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient-accumulation-steps must be positive")
    if (
        args.mlp_chunk_size is not None
        and args.mlp_chunk_size <= 0
        or args.norm_chunk_size is not None
        and args.norm_chunk_size <= 0
    ):
        raise ValueError("Stage B chunk sizes must be positive")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("--warmup-ratio must be in [0, 1)")
    if args.lr_schedule == "wsd-linear":
        if not 0.0 < args.wsd_decay_ratio < 1.0:
            raise ValueError("--wsd-decay-ratio must be in (0, 1)")
        if args.warmup_ratio >= 1.0 - args.wsd_decay_ratio:
            raise ValueError("WSD warmup and decay ratios leave no stable interval")
    if not 0.0 <= args.min_learning_rate_ratio <= 1.0:
        raise ValueError("--min-learning-rate-ratio must be in [0, 1]")
    if args.backbone_lr_scale <= 0.0:
        raise ValueError("--backbone-lr-scale must be positive")
    if args.embedding_lr_scale is not None and args.embedding_lr_scale <= 0.0:
        raise ValueError("--embedding-lr-scale must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    model_type = backbone_model_type(args.model)
    allow_single_cuda = bool(getattr(args, "allow_single_compact_cuda", False))
    if allow_single_cuda and model_type != "lfm2":
        raise RuntimeError(
            "--allow-single-compact-cuda is supported only for the compact LFM2 backbone"
        )
    device_type, device_index, backend = _stage_b_execution_target(
        args.device,
        cuda_available=torch_device_available(torch, "cuda"),
        npu_available=torch_device_available(torch, "npu"),
        world_size=world_size,
        local_rank=local_rank,
        dtype=args.dtype,
        cpu_offload=args.fsdp_cpu_offload,
        allow_single_cuda=allow_single_cuda,
    )

    compute_dtype = torch.bfloat16
    if device_type in {"cuda", "npu"}:
        assert device_index is not None
        configure_torch_accelerator(torch, device_type, device_index)
        device = torch.device(device_type, device_index)
    else:
        device = torch.device("cpu")

    accelerator_memory_bytes = (
        int(torch.cuda.get_device_properties(device_index).total_memory)
        if device_type == "cuda" and device_index is not None
        else None
    )
    if device_type == "cuda" and world_size == 1 and (
        accelerator_memory_bytes is None or accelerator_memory_bytes < 20 * 1024**3
    ):
        raise RuntimeError("single-CUDA compact Stage B requires at least 20 GiB device memory")
    performance_profile = _resolve_stage_b_performance_profile(
        model_type=model_type,
        device_type=device_type,
        accelerator_memory_bytes=accelerator_memory_bytes,
        cpu_offload=args.fsdp_cpu_offload,
        micro_batch_size=args.micro_batch_size,
        mlp_chunk_size=args.mlp_chunk_size,
        norm_chunk_size=args.norm_chunk_size,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    args.micro_batch_size = performance_profile.micro_batch_size
    args.mlp_chunk_size = performance_profile.mlp_chunk_size
    args.norm_chunk_size = performance_profile.norm_chunk_size
    args.gradient_checkpointing = performance_profile.gradient_checkpointing

    gradient_accumulation_steps = stage_b_gradient_accumulation_steps(
        world_size=world_size,
        micro_batch_size=args.micro_batch_size,
        target_global_batch_size=args.target_global_batch_size,
        explicit_steps=args.gradient_accumulation_steps,
    )
    effective_batch = args.micro_batch_size * gradient_accumulation_steps * world_size

    single_npu_stage_b = device_type == "npu" and world_size == 1
    if single_npu_stage_b and model_type != "lfm2":
        raise RuntimeError(
            "single-NPU Stage B is supported only for the compact LFM2 CID-v1-0.4B backbone; "
            "larger backbones require at least four NPU ranks"
        )
    rendezvous_dir = _init_stage_b_process_group(
        dist,
        backend=backend,
        world_size=world_size,
        timeout_seconds=args.stage_b_init_timeout_seconds,
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        adapter_config = ILLaDACIDConfig(
            max_thought_slots=args.thought_capacity,
            max_display_tokens=args.max_display_tokens,
            display_canvas_tokens=args.display_canvas_tokens,
            semantic_head_version=2,
            backbone_protocol=args.backbone_protocol,
            interaction_architecture=args.interaction_architecture,
            thought_tokens=getattr(args, "thought_tokens", 0),
            ordered_preserve_backbone_dtype=getattr(args, "ordered_preserve_backbone_dtype", False),
            display_initialization=args.display_initialization,
            identity_initial_mask_tokens=args.identity_initial_mask_tokens,
        )
        dataset_manifest = inspect_dataset(args.data)
        mix_data = getattr(args, "language_sft_data", None)
        mix_fraction = float(getattr(args, "language_sft_token_fraction", 0.2))
        mix_prompt_cap = int(getattr(args, "language_sft_max_prompt_tokens", 1024))
        combined_dataset_sha256, _language_manifest = mixed_dataset_identity(
            dataset_manifest.sha256, mix_data,
            token_fraction=mix_fraction, max_prompt_tokens=mix_prompt_cap,
            max_display_tokens=args.max_display_tokens, model_identity=args.model,
            sampling_seed=args.seed, rollout_horizon=args.rollout_horizon,
            max_examples=args.max_examples,
        )
        native_revision_course = None
        if not args.native_revision_course and (
            args.native_revision_course_sha256 or args.native_revision_course_lineage
            or args.native_revision_course_lineage_sha256
            or args.native_revision_course_weight != 0.25
        ):
            raise ValueError("native revision options require --native-revision-course")
        if args.native_revision_course:
            if (args.backbone_protocol != "lfm-native"
                    or not args.native_revision_course_sha256
                    or not args.native_revision_course_lineage
                    or not args.native_revision_course_lineage_sha256):
                raise ValueError("native revision course requires LFM, SHA256 and lineage manifest")
            from cid.model.native_revision_course import NativeRevisionCourse

            native_revision_course = NativeRevisionCourse(
                args.native_revision_course,
                expected_sha=args.native_revision_course_sha256,
                training_sha=dataset_manifest.sha256,
                init_checkpoint=args.init_stage_b_checkpoint,
                resume=args.resume,
                lineage_path=args.native_revision_course_lineage,
                lineage_sha=args.native_revision_course_lineage_sha256,
                weight=args.native_revision_course_weight,
            )
            combined_dataset_sha256 = hashlib.sha256(
                (f"{combined_dataset_sha256}:{native_revision_course.sha256}:"
                 f"{native_revision_course.lineage_sha256}:{native_revision_course.weight}").encode()
            ).hexdigest()
        native_need_route_index = None
        if args.native_need_route_index:
            if native_revision_course is None or not args.native_need_route_index_sha256:
                raise ValueError("native Need route index requires its verified revision lineage")
            from cid.model.native_need_route import NativeNeedRouteIndex

            native_need_route_index = NativeNeedRouteIndex(
                args.native_need_route_index, expected_sha=args.native_need_route_index_sha256,
                training_sha=dataset_manifest.sha256, revision_course=native_revision_course,
                weight=args.native_need_route_weight,
            )
            combined_dataset_sha256 = hashlib.sha256(
                (f"{combined_dataset_sha256}:{native_need_route_index.sha256}:"
                 f"{native_need_route_index.weight}").encode()
            ).hexdigest()
        elif args.native_need_route_index_sha256 or args.native_need_route_weight != 0.25:
            raise ValueError("native Need route options require --native-need-route-index")
        prefix_replay_ratio = args.native_aux_prefix_replay_transitions_per_aux
        prefix_expected_sha = args.native_aux_prefix_expected_order_sha256
        if prefix_expected_sha is not None and (
            not prefix_replay_ratio or len(prefix_expected_sha) != 64
            or any(c not in "0123456789abcdef" for c in prefix_expected_sha)
        ):
            raise ValueError("native prefix expected order SHA requires enabled prefix")
        if prefix_replay_ratio < 0:
            raise ValueError("native auxiliary replay prefix ratio cannot be negative")
        if prefix_replay_ratio:
            if (native_revision_course is None or args.backbone_protocol != "lfm-native"
                    or world_size != 1 or args.micro_batch_size != 1 or single_npu_stage_b):
                raise ValueError(
                    "native auxiliary prefix requires LFM revision course, CUDA/CPU DCP, "
                    "world size 1, micro 1"
                )
            from cid.model.native_curriculum_order import native_prefix_dataset_identity

            combined_dataset_sha256 = native_prefix_dataset_identity(
                combined_dataset_sha256, replay_ratio=prefix_replay_ratio,
                language_fraction=mix_fraction if mix_data else 0.0,
                expected_order_sha=prefix_expected_sha, seed=args.seed,
                no_shuffle=args.no_shuffle,
            )
        validate_neural_training_contract(
            dataset_manifest,
            max_argument_slots=adapter_config.max_argument_slots,
            max_need_slots=adapter_config.max_need_slots,
        )
        if dataset_manifest.thought_capacity_required > args.thought_capacity:
            raise ValueError(
                "training data requires a larger TCT capacity: "
                f"{dataset_manifest.thought_capacity_required} > {args.thought_capacity}"
            )

        examples, validation_examples = _index_train_and_load_validation_examples(
            args.data,
            validation_data_path=args.validation_data,
            max_examples=args.max_examples,
            max_validation_examples=args.max_validation_examples,
        )
        windows = balance_rollout_windows_by_semantic_task(
            trajectory_rollout_windows(examples, max_horizon=args.rollout_horizon)
        )
        if native_revision_course is not None:
            exposures = native_revision_course.exposure_windows(examples)
            windows = (*windows, *exposures)
            if rank == 0:
                print(
                    f"native revision course auxiliary windows={len(exposures)} "
                    f"weight={native_revision_course.weight}",
                    flush=True,
                )
        if native_need_route_index is not None:
            need_windows = native_need_route_index.exposure_windows(examples)
            windows = (*windows, *need_windows)
            if rank == 0:
                print(f"native Need route windows={len(need_windows)} "
                      f"weight={native_need_route_index.weight}", flush=True)
        language_plan = None
        if mix_data:
            tokenizer = load_cid_tokenizer(args.model)
            language_plan = prepare_language_mix(
                windows, mix_data, tokenizer,
                token_fraction=mix_fraction, max_prompt_tokens=mix_prompt_cap,
                max_display_tokens=args.max_display_tokens, seed=args.seed,
                backbone_protocol=args.backbone_protocol,
                cid_data_path=args.data, cid_sha256=dataset_manifest.sha256,
            )
            windows, mixed_report = language_plan.for_epoch(1)
            if rank == 0:
                print("language_sft " + json.dumps(mixed_report, sort_keys=True), flush=True)
        if not windows:
            raise ValueError("training data contains no adjacent thought transitions")
        validation_windows = balance_rollout_windows_by_semantic_task(
            trajectory_rollout_windows(
                validation_examples,
                max_horizon=args.rollout_horizon,
            )
        )
        transition_count_total = sum(len(window.source_steps) for window in windows)
        validation_transition_count_total = sum(
            len(window.source_steps) for window in validation_windows
        )
        local_validation_windows = (
            shard_rollout_windows(
                validation_windows,
                world_size=world_size,
                rank=rank,
                seed=args.seed,
                epoch=0,
                shuffle=False,
                micro_batch_size=args.micro_batch_size,
                portable_bucket_order=True,
            )
            if validation_windows
            else ()
        )

        resume_rank0_state = None
        if args.resume:
            resume_path = Path(args.resume)
            resume_state_path = (
                resume_path if single_npu_stage_b else resume_path / "rank-0000.pt"
            )
            resume_rank0_state = torch.load(
                resume_state_path,
                map_location="cpu",
                weights_only=False,
            )
        stage_b_data_order_version = (
            int(resume_rank0_state.get("data_order_version", 1))
            if resume_rank0_state is not None
            else 5
        )
        if (
            resume_rank0_state is not None
            and int(
                resume_rank0_state["trainer_state"].get("rollout_windows_seen_in_epoch", 0)
            )
            == 0
        ):
            stage_b_data_order_version = max(stage_b_data_order_version, 5)

        lr_decay_steps = max(
            1,
            sum(
                stage_b_optimizer_steps_per_epoch(
                    (
                        language_plan.for_epoch(epoch)[0]
                        if language_plan is not None
                        else windows
                    ),
                    world_size=world_size,
                    micro_batch_size=args.micro_batch_size,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    seed=args.seed,
                    epoch=epoch,
                    shuffle=not args.no_shuffle,
                    length_aware=True,
                    portable_bucket_order=True,
                    balanced_bucket_order=stage_b_data_order_version >= 5,
                )
                for epoch in range(1, args.epochs + 1)
            ),
        )
        warmup_steps = (
            max(1, round(lr_decay_steps * args.warmup_ratio))
            if args.warmup_ratio > 0.0
            else 0
        )
        lr_schedule = args.lr_schedule
        lr_decay_start_steps = (
            max(warmup_steps, round(lr_decay_steps * (1.0 - args.wsd_decay_ratio)))
            if lr_schedule == "wsd-linear"
            else 0
        )
        if resume_rank0_state is not None:
            saved_trainer_config = resume_rank0_state["trainer_config"]
            lr_decay_steps = int(saved_trainer_config["lr_decay_steps"])
            warmup_steps = int(saved_trainer_config["warmup_steps"])
            lr_schedule = str(saved_trainer_config.get("lr_schedule", "cosine"))
            lr_decay_start_steps = int(saved_trainer_config.get("lr_decay_start_steps", 0))

        tokenizer = load_cid_tokenizer(args.model)

        def load_adapter() -> tuple[ILLaDACIDAdapter, ILLaDATextEncoder]:
            # Keep the initial FP32 model on host memory. On CUDA, FSDP's device_id moves
            # each wrap unit onto the local GPU while sharding it; on CPU it shards in place.
            model = load_cid_adapter_from_pretrained(
                args.model,
                config=adapter_config,
                freeze_backbone=True,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            if args.init_stage_b_checkpoint and device_type != "cuda":
                initialize_stage_b_from_fsdp_checkpoint(model, args.init_stage_b_checkpoint)
            if args.init_cid_checkpoint:
                load_cid_adapter_checkpoint(
                    model,
                    args.init_cid_checkpoint,
                    tokenizer=tokenizer,
                    expected_semantic_pooling=args.semantic_pooling,
                    allow_ordered_warmstart=getattr(args, "warmstart_legacy_heads", False),
                    # Stage B starts a NEW optimizer. Older Stage A weights
                    # remain valid initialization even if its teacher-label
                    # semantics predate the current contract. Only resuming
                    # an old optimizer under changed supervision is rejected.
                )
            snapshot = ILLaDATextEncoder.from_frozen_snapshot(
                model,
                tokenizer,
                device=device,
                dtype=compute_dtype,
                embedding_device="cpu",
                pooling_mode=args.semantic_pooling,
            )
            # Ascend ranks have ample device memory but commonly share a tighter host-memory
            # cgroup. Move each freshly loaded model to its NPU before the next rank loads.
            if device_type == "npu":
                model.set_device_value_validation(False)
                model = model.to(device)
            model.set_backbone_trainable(not args.freeze_backbone)
            grouped_moe_layers = (
                model.pack_trainable_moe_experts()
                if device_type == "cuda"
                else 0
            )
            model._cid_stage_b_grouped_moe_layers = grouped_moe_layers
            if args.gradient_checkpointing:
                model.set_gradient_checkpointing(True, use_reentrant=False)
            model.set_mlp_chunk_size(args.mlp_chunk_size)
            model.set_norm_chunk_size(args.norm_chunk_size)
            return model, snapshot

        adapter = None
        text_encoder = None
        for loading_rank in range(world_size):
            if rank == loading_rank:
                adapter, text_encoder = load_adapter()
            dist.barrier()
        if adapter is None or text_encoder is None:
            raise RuntimeError("failed to load Stage B CID model on this training rank")
        grouped_moe_layers = int(getattr(adapter, "_cid_stage_b_grouped_moe_layers", 0))

        optimizer_groups = stage_b_adamw_parameter_groups(
            adapter,
            backbone_lr_scale=args.backbone_lr_scale,
            embedding_lr_scale=args.embedding_lr_scale,
            weight_decay=args.weight_decay,
        )
        if single_npu_stage_b:
            training_model = wrap_npu_autocast(torch, adapter, dtype=compute_dtype)
            gradient_clipper = None
        else:
            training_model = wrap_stage_b_fsdp(
                adapter,
                device_id=device,
                compute_dtype=compute_dtype,
                cpu_offload=args.fsdp_cpu_offload,
                throughput_optimized=performance_profile.name == "illada-high-memory",
                no_sync_accumulation=args.fsdp_no_sync_accumulation,
                aggressive_prefetch=args.fsdp_aggressive_prefetch,
            )
            if args.init_stage_b_checkpoint and device_type == "cuda":
                initialize_stage_b_from_fsdp_shards(
                    training_model, adapter, args.init_stage_b_checkpoint
                )
            gradient_clipper = training_model.clip_grad_norm_
        optimizer = torch.optim.AdamW(
            optimizer_groups,
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            foreach=False,
        )
        tensorizer = ILLaDATrajectoryTensorizer(
            adapter,
            tokenizer,
            text_encoder=text_encoder,
            display_canvas_slack_max=args.display_canvas_slack_max,
            display_canvas_slack_limit=args.display_canvas_slack_limit,
            native_revision_course=native_revision_course,
            native_need_route_index=native_need_route_index,
        )
        trainer = CIDTrainer(
            adapter,
            tensorizer,
            CIDTrainerConfig(
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                micro_batch_size=args.micro_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_grad_norm=args.max_grad_norm,
                warmup_steps=warmup_steps,
                lr_decay_steps=lr_decay_steps,
                lr_schedule=lr_schedule,
                lr_decay_start_steps=lr_decay_start_steps,
                min_learning_rate_ratio=args.min_learning_rate_ratio,
                timestep_min=args.timestep_min,
                timestep_max=args.timestep_max,
                rollout_horizon=args.rollout_horizon,
                rollout_allocation_threshold=args.rollout_allocation_threshold,
                rollout_max_allocations_per_step=args.rollout_max_allocations_per_step,
                rollout_display_repetition_score_multiplier=(
                    args.rollout_display_repetition_score_multiplier
                ),
                teacher_forcing_epochs=args.teacher_forcing_epochs,
                rollout_ramp_epochs=args.rollout_ramp_epochs,
                semantic_pooling=args.semantic_pooling,
                seed=args.seed,
            ),
            optimizer=optimizer,
            forward_model=training_model,
            gradient_clipper=gradient_clipper,
        )
        loaded_checkpoint_metadata = None
        if args.resume:
            if single_npu_stage_b:
                trainer.load_checkpoint(
                    args.resume,
                    expected_dataset_sha256=combined_dataset_sha256,
                )
            else:
                loaded_checkpoint_metadata = load_stage_b_checkpoint(
                    training_model,
                    optimizer,
                    trainer,
                    args.resume,
                    expected_dataset_sha256=combined_dataset_sha256,
                )
        else:
            trainer.reseed(args.seed + rank)
        if trainer.state.rollout_windows_seen_in_epoch == 0:
            trainer.data_order_version = max(trainer.data_order_version, 5)

        saved_world_size = (
            int(loaded_checkpoint_metadata["world_size"])
            if loaded_checkpoint_metadata is not None
            else world_size
        )
        world_size_changed = saved_world_size != world_size
        if prefix_replay_ratio and (
            world_size_changed or trainer.data_order_version < 5
        ):
            raise ValueError("native prefix resume requires original single rank v5 order")
        saved_partial_windows = (
            int(resume_rank0_state["trainer_state"].get("rollout_windows_seen_in_epoch", 0))
            if resume_rank0_state is not None
            else 0
        )
        resume_epoch_progress = (
            loaded_checkpoint_metadata.get("epoch_progress")
            if loaded_checkpoint_metadata is not None
            else None
        )
        if world_size_changed and saved_partial_windows and trainer.data_order_version < 4:
            raise ValueError(
                "cross-world-size Stage B mid-epoch resume requires data-order v4; "
                "resume this legacy checkpoint with its original world size"
            )
        if world_size_changed and saved_partial_windows and resume_epoch_progress is None:
            raise ValueError(
                "cross-world-size Stage B resume requires a v3 partial-epoch data cursor"
            )

        output_dir = Path(args.output_dir)
        embedding_lr_scale = (
            args.embedding_lr_scale
            if args.embedding_lr_scale is not None
            else args.backbone_lr_scale
        )
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"stage=B device={device} world_size={world_size} dtype={args.dtype} "
                f"optimizer=adamw examples={len(examples)} transitions={transition_count_total} "
                f"validation_examples={len(validation_examples)} "
                f"validation_transitions={validation_transition_count_total} "
                f"performance_profile={performance_profile.name} "
                f"micro_batch={args.micro_batch_size} "
                f"target_global_batch={args.target_global_batch_size} "
                f"effective_batch={effective_batch} grad_accum={gradient_accumulation_steps} "
                f"mlp_chunk={args.mlp_chunk_size} norm_chunk={args.norm_chunk_size} "
                f"gradient_checkpointing={int(args.gradient_checkpointing)} "
                f"grouped_moe_layers={grouped_moe_layers} "
                f"peak_cid_lr={args.learning_rate:.3e} "
                f"peak_backbone_lr={args.learning_rate * args.backbone_lr_scale:.3e} "
                f"peak_embedding_lr={args.learning_rate * embedding_lr_scale:.3e} "
                f"lr_schedule={lr_schedule} warmup_steps={warmup_steps} "
                f"decay_start_steps={lr_decay_start_steps} lr_decay_steps={lr_decay_steps} "
                f"target_epochs={args.epochs}",
                flush=True,
            )
        dist.barrier()

        if args.log_every_steps <= 0:
            raise ValueError("--log-every-steps must be positive")
        if args.checkpoint_every_steps <= 0:
            raise ValueError("--checkpoint-every-steps must be positive")
        metrics_path = output_dir / f"train_metrics.rank-{rank:04d}.jsonl"
        validation_metrics_path = output_dir / "validation_metrics.jsonl"
        run_started = time.monotonic()
        next_checkpoint_step = (
            trainer.state.optimizer_steps // args.checkpoint_every_steps + 1
        ) * args.checkpoint_every_steps
        # Only periodic checkpoints created in this process are disposable. A resume
        # checkpoint may be a persistent epoch snapshot and must never be deleted.
        last_periodic_checkpoint = None

        if trainer.state.epochs_completed >= args.epochs:
            if rank == 0:
                print(
                    f"Stage B target already satisfied: "
                    f"epochs_completed={trainer.state.epochs_completed} target={args.epochs}",
                    flush=True,
                )
            return

        first_epoch = trainer.state.epochs_completed + 1
        for epoch in range(first_epoch, args.epochs + 1):
            if language_plan is not None:
                windows, mixed_report = language_plan.for_epoch(epoch)
                if rank == 0:
                    print(
                        "language_sft " + json.dumps(mixed_report, sort_keys=True),
                        flush=True,
                    )
            epoch_base_consumed: dict[str, int] = {}
            if epoch == first_epoch and resume_epoch_progress is not None:
                if int(resume_epoch_progress.get("epoch", epoch)) != epoch:
                    raise ValueError("Stage B checkpoint epoch cursor does not match trainer state")
                cursor_name = (
                    "consumed_by_bucket" if world_size_changed else "base_consumed_by_bucket"
                )
                epoch_base_consumed = {
                    str(key): int(value)
                    for key, value in resume_epoch_progress.get(cursor_name, {}).items()
                }
            epoch_shard = shard_rollout_windows(
                windows,
                world_size=world_size,
                rank=rank,
                seed=args.seed,
                epoch=epoch,
                shuffle=not args.no_shuffle,
                micro_batch_size=args.micro_batch_size,
                consumed_windows_by_bucket=epoch_base_consumed,
                length_aware=trainer.data_order_version >= 2,
                zero_gradient_padding=trainer.data_order_version >= 3,
                portable_bucket_order=trainer.data_order_version >= 4,
                balanced_bucket_order=trainer.data_order_version >= 5,
            )
            prefix_manifest = None
            if prefix_replay_ratio:
                if epoch_base_consumed:
                    raise ValueError("native prefix does not support elastic bucket resume")
                from cid.model.native_curriculum_order import (
                    native_prefix_resume_state,
                    order_native_aux_prefix,
                    validate_native_prefix_resume,
                )

                display_modes = {
                    key: entry["mode"] for key, entry in native_revision_course.entries.items()
                }
                need_modes = (
                    {key: entry["mode"] for key, entry in native_need_route_index.entries.items()}
                    if native_need_route_index is not None else {}
                )
                epoch_shard = order_native_aux_prefix(
                    epoch_shard, display_modes=display_modes, need_modes=need_modes,
                    replay_transitions_per_aux=prefix_replay_ratio,
                    language_fraction=mix_fraction if mix_data else 0.0,
                )
                last_aux = max(
                    (position for position, window in enumerate(epoch_shard)
                     if window.native_revision_course or window.native_need_route),
                    default=-1,
                )
                prefix = epoch_shard[:last_aux + 1]
                enc = [
                    (w.example.example_id, w.source_steps, float(w.loss_weight).hex(),
                     w.is_language_sft, w.native_revision_course, w.native_need_route)
                    for w in epoch_shard
                ]
                order_sha = hashlib.sha256(
                    json.dumps(enc, separators=(",", ":")).encode()
                ).hexdigest()
                validate_native_prefix_resume(
                    order_sha, trainer.state.rollout_windows_seen_in_epoch,
                    resume_epoch_progress if epoch == first_epoch else None,
                )
                if epoch == 1 and prefix_expected_sha and order_sha != prefix_expected_sha:
                    raise ValueError("native auxiliary prefix differs from predeclared order SHA")
                prefix_modes: dict[str, int] = {}
                prefix_mass = {"ordinary": 0.0, "display": 0.0, "need": 0.0, "language": 0.0}
                for w in prefix:
                    kind = (
                        "display" if w.native_revision_course
                        else "need" if w.native_need_route
                        else "language" if w.is_language_sft else "ordinary"
                    )
                    prefix_mass[kind] += len(w.source_steps) * w.loss_weight
                    if kind in {"display", "need"}:
                        mode_map = display_modes if kind == "display" else need_modes
                        mode = mode_map[(w.example.example_id, w.source_steps[0])]
                        mode_key = f"{kind}:{mode}"
                        prefix_modes[mode_key] = prefix_modes.get(mode_key, 0) + 1
                prefix_manifest = {
                    "format": "cid-native-aux-prefix-v1",
                    "epoch": epoch, "dataset_sha256": combined_dataset_sha256,
                    "order_sha256": order_sha,
                    "predeclared_epoch1_order_sha256": prefix_expected_sha,
                    "seed": args.seed, "no_shuffle": args.no_shuffle,
                    "replay_transitions_per_aux": prefix_replay_ratio,
                    "language_target_fraction": mix_fraction if mix_data else 0.0,
                    "windows_through_last_aux": last_aux + 1,
                    "transitions_through_last_aux": sum(len(w.source_steps) for w in prefix),
                    "prefix_mode_counts": prefix_modes, "prefix_nominal_mass": prefix_mass,
                    "total_windows": len(epoch_shard),
                    "resume_contract": "single-rank canonical order and exact local-window offset",
                }
                manifest_path = output_dir / f"native-aux-prefix-epoch-{epoch}.json"
                if manifest_path.exists():
                    if json.loads(manifest_path.read_text()) != prefix_manifest:
                        raise ValueError("native auxiliary prefix epoch order differs on resume")
                else:
                    manifest_path.write_text(json.dumps(prefix_manifest, indent=2) + "\n")
                print(
                    "native_aux_prefix " + json.dumps(prefix_manifest, sort_keys=True),
                    flush=True,
                )
            total_local_windows = len(epoch_shard)
            resumed_windows = trainer.state.rollout_windows_seen_in_epoch
            if resumed_windows:
                if resumed_windows >= total_local_windows:
                    raise ValueError(
                        "checkpoint rollout position is outside the current epoch shard"
                    )
                if rank == 0:
                    print(
                        f"resume stage=B epoch={epoch} "
                        f"optimizer_steps={trainer.state.optimizer_steps} "
                        f"windows_seen={resumed_windows}/{total_local_windows}",
                        flush=True,
                    )
            local_windows = epoch_shard[resumed_windows:]
            if world_size_changed and rank == 0 and epoch == first_epoch:
                print(
                    f"elastic-resume stage=B old_world_size={saved_world_size} "
                    f"new_world_size={world_size} optimizer_steps={trainer.state.optimizer_steps}",
                    flush=True,
                )
            # Preserve deterministic indexed rollout order; materialize only
            # the current microbatch to prevent multi-rank host-memory OOM.
            rollout_probability = trainer.rollout_probability()

            def report_progress(
                progress,
                *,
                current_epoch: int = epoch,
                current_rollout_probability: float = rollout_probability,
                current_total_windows: int = total_local_windows,
                current_epoch_shard=epoch_shard,
                current_base_consumed=epoch_base_consumed,
                current_epoch_windows=windows,
                current_prefix_manifest=prefix_manifest,
            ) -> None:
                nonlocal next_checkpoint_step, last_periodic_checkpoint
                group_lrs = {
                    str(group.get("group_name", index)): float(group["lr"])
                    for index, group in enumerate(optimizer.param_groups)
                }
                backbone_lrs = [
                    lr for name, lr in group_lrs.items() if name.startswith("backbone-")
                ]
                embedding_lrs = [
                    lr for name, lr in group_lrs.items() if name.startswith("embedding-")
                ]
                cid_lrs = [lr for name, lr in group_lrs.items() if name.startswith("cid-")]
                record = {
                    "timestamp": time.time(),
                    "elapsed_seconds": time.monotonic() - run_started,
                    "epoch": current_epoch,
                    "rank": rank,
                    "world_size": world_size,
                    "optimizer_steps": progress.optimizer_steps,
                    "interval_transitions": progress.transitions,
                    "mean_loss": progress.mean_loss,
                    "raw_mean_loss": progress.raw_mean_loss,
                    "component_losses": progress.component_mean_losses,
                    "learning_rate": progress.learning_rate,
                    "backbone_learning_rate": min(backbone_lrs) if backbone_lrs else None,
                    "embedding_learning_rate": min(embedding_lrs) if embedding_lrs else None,
                    "cid_learning_rate": max(cid_lrs) if cid_lrs else None,
                    "rollout_probability": current_rollout_probability,
                    "windows_seen_in_epoch": progress.rollout_windows_seen_in_epoch,
                    "windows_total_in_epoch": current_total_windows,
                    "effective_batch": effective_batch,
                }
                if current_prefix_manifest is not None:
                    record["native_aux_prefix_order_sha256"] = (
                        current_prefix_manifest["order_sha256"]
                    )
                    record["native_aux_prefix_replay_ratio"] = prefix_replay_ratio
                if native_revision_course is not None:
                    record["native_revision_course_sha256"] = native_revision_course.sha256
                    record["native_revision_course_weight"] = native_revision_course.weight
                    record["native_revision_course_lineage_sha256"] = (
                        native_revision_course.lineage_sha256
                    )
                    record["native_revision_course_transitions"] = dict(
                        native_revision_course.counts
                    )
                    record["native_revision_course_label_tokens"] = dict(
                        native_revision_course.label_counts
                    )
                if native_need_route_index is not None:
                    record["native_need_route_sha256"] = native_need_route_index.sha256
                    record["native_need_route_weight"] = native_need_route_index.weight
                    record["native_need_route_transitions"] = dict(native_need_route_index.counts)
                    record["native_need_route_labels"] = dict(native_need_route_index.source_labels)
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                if rank == 0:
                    print(
                        f"progress stage=B epoch={current_epoch} "
                        f"optimizer_steps={progress.optimizer_steps} "
                        f"loss={progress.mean_loss:.6f} raw_loss={progress.raw_mean_loss:.6f} "
                        f"windows={progress.rollout_windows_seen_in_epoch}/{current_total_windows}",
                        flush=True,
                    )

                checkpoint_due = progress.optimizer_steps >= next_checkpoint_step
                if (
                    not checkpoint_due
                    or progress.rollout_windows_seen_in_epoch >= current_total_windows
                ):
                    return

                clean = torch.tensor(
                    [1 if trainer.pending_accumulation_steps == 0 else 0],
                    device=device,
                    dtype=torch.int32,
                )
                dist.all_reduce(clean, op=dist.ReduceOp.MIN)
                if int(clean.item()) == 0:
                    return

                checkpoint = output_dir / (
                    f"stage-b-step-{progress.optimizer_steps:08d}.pt"
                    if single_npu_stage_b
                    else f"stage-b-step-{progress.optimizer_steps:08d}"
                )
                if single_npu_stage_b:
                    trainer.save_checkpoint(
                        checkpoint,
                        dataset_sha256=combined_dataset_sha256,
                    )
                else:
                    consumed_by_bucket = stage_b_consumed_windows_by_bucket(
                        current_epoch_windows,
                        current_epoch_shard,
                        local_windows_seen=progress.rollout_windows_seen_in_epoch,
                        world_size=world_size,
                        base_consumed_by_bucket=current_base_consumed,
                    )
                    save_stage_b_checkpoint(
                        training_model,
                        optimizer,
                        trainer,
                        checkpoint,
                        dataset_sha256=combined_dataset_sha256,
                        epoch_progress={
                            "epoch": current_epoch,
                            "base_consumed_by_bucket": current_base_consumed,
                            "consumed_by_bucket": consumed_by_bucket,
                            **(
                                native_prefix_resume_state(
                                    current_prefix_manifest["order_sha256"],
                                    progress.rollout_windows_seen_in_epoch,
                                )
                                if current_prefix_manifest is not None else {}
                            ),
                        },
                    )
                previous = last_periodic_checkpoint
                last_periodic_checkpoint = checkpoint
                if rank == 0:
                    latest = output_dir / (
                        "stage-b-latest.pt" if single_npu_stage_b else "stage-b-latest"
                    )
                    latest.unlink(missing_ok=True)
                    latest.symlink_to(
                        checkpoint.name, target_is_directory=not single_npu_stage_b
                    )
                    if previous is not None and previous != checkpoint:
                        if single_npu_stage_b:
                            previous.unlink(missing_ok=True)
                        else:
                            shutil.rmtree(previous, ignore_errors=True)
                    print(
                        f"checkpoint stage=B optimizer_steps={progress.optimizer_steps} "
                        f"path={checkpoint}",
                        flush=True,
                    )
                while next_checkpoint_step <= progress.optimizer_steps:
                    next_checkpoint_step += args.checkpoint_every_steps

            report = trainer.train_rollout_windows(
                local_windows,
                epochs=1,
                shuffle=False,
                preserve_order=True,
                progress_every_optimizer_steps=args.log_every_steps,
                progress_callback=report_progress,
                indexed_data_path=args.data,
            )
            aggregate = torch.tensor(
                [
                    report.mean_loss * report.transitions,
                    report.raw_mean_loss * report.transitions,
                    float(report.transitions),
                ],
                device=device,
                dtype=torch.float32 if device_type == "npu" else torch.float64,
            )
            dist.all_reduce(aggregate)
            mean_loss = float(aggregate[0] / aggregate[2])
            raw_mean_loss = float(aggregate[1] / aggregate[2])
            transition_count = int(aggregate[2])

            checkpoint = output_dir / (
                f"stage-b-epoch-{epoch:04d}.pt"
                if single_npu_stage_b
                else f"stage-b-epoch-{epoch:04d}"
            )
            if single_npu_stage_b:
                trainer.save_checkpoint(
                    checkpoint,
                    dataset_sha256=combined_dataset_sha256,
                )
            else:
                save_stage_b_checkpoint(
                    training_model,
                    optimizer,
                    trainer,
                    checkpoint,
                    dataset_sha256=combined_dataset_sha256,
                )
            if rank == 0:
                step_alias = output_dir / (
                    f"stage-b-step-{trainer.state.optimizer_steps:08d}.pt"
                    if single_npu_stage_b
                    else f"stage-b-step-{trainer.state.optimizer_steps:08d}"
                )
                _replace_checkpoint_alias(
                    step_alias,
                    checkpoint,
                    target_is_directory=not single_npu_stage_b,
                )
                _replace_checkpoint_alias(
                    output_dir / (
                        "stage-b-latest.pt" if single_npu_stage_b else "stage-b-latest"
                    ),
                    checkpoint,
                    target_is_directory=not single_npu_stage_b,
                )
                if last_periodic_checkpoint is not None:
                    if single_npu_stage_b:
                        last_periodic_checkpoint.unlink(missing_ok=True)
                    else:
                        shutil.rmtree(last_periodic_checkpoint, ignore_errors=True)
                    last_periodic_checkpoint = None
            dist.barrier()

            validation_mean_loss = None
            if local_validation_windows:
                teacher_forced_report = trainer.evaluate_rollout_windows(
                    local_validation_windows,
                    seed=args.seed + 1_000_003,
                    rollout_probability=0.0,
                )
                teacher_forced = _aggregate_validation_report(
                    teacher_forced_report,
                    torch_module=torch,
                    dist_module=dist,
                    device=device,
                    device_type=device_type,
                    distributed=True,
                )
                free_rollout_report = trainer.evaluate_rollout_windows(
                    local_validation_windows,
                    seed=args.seed + 1_000_003,
                    rollout_probability=1.0,
                )
                free_rollout = _aggregate_validation_report(
                    free_rollout_report,
                    torch_module=torch,
                    dist_module=dist,
                    device=device,
                    device_type=device_type,
                    distributed=True,
                )
                validation_mean_loss = float(teacher_forced["mean_loss"])
                validation_raw_mean_loss = float(teacher_forced["raw_mean_loss"])
                validation_transitions = int(teacher_forced["transitions"])
                if rank == 0:
                    validation_record = {
                        "timestamp": time.time(),
                        "elapsed_seconds": time.monotonic() - run_started,
                        "epoch": epoch,
                        "optimizer_steps": trainer.state.optimizer_steps,
                        "validation_examples": len(validation_examples),
                        "validation_transitions": validation_transitions,
                        "validation_mean_loss": validation_mean_loss,
                        "validation_raw_mean_loss": validation_raw_mean_loss,
                        "validation_seed": args.seed + 1_000_003,
                        "objective": "teacher_forced_and_free_rollout_fixed_noise",
                        "teacher_forced": teacher_forced,
                        "free_rollout": free_rollout,
                        "checkpoint": str(checkpoint),
                    }
                    with validation_metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(validation_record, sort_keys=True) + "\n")

            if rank == 0:
                validation_text = (
                    "disabled"
                    if validation_mean_loss is None
                    else f"{validation_mean_loss:.6f}"
                )
                print(
                    f"epoch={epoch} transitions={transition_count} "
                    f"optimizer_steps={trainer.state.optimizer_steps} mean_loss={mean_loss:.6f} "
                    f"raw_mean_loss={raw_mean_loss:.6f} validation_loss={validation_text} "
                    f"rollout_probability={rollout_probability:.3f} checkpoint={checkpoint}",
                    flush=True,
                )
    except BaseException as error:
        _fail_distributed_rank(dist, error)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if rendezvous_dir is not None:
            shutil.rmtree(rendezvous_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="cid")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="run the asynchronous static-source demo")
    synthetic = subparsers.add_parser(
        "generate-synthetic",
        help="generate deterministic CID mechanism-training trajectories",
    )
    synthetic.add_argument("--output", required=True)
    synthetic.add_argument("--count-per-family", type=int, default=32)
    synthetic.add_argument("--seed", type=int, default=0)
    synthetic.add_argument("--thought-capacity", type=int, default=8)
    computational = subparsers.add_parser(
        "build-computational-training",
        help="build generated calculator/Python/lookup semantic teacher tasks",
    )
    computational.add_argument(
        "--tasks-output", default="data/generated/computational-teacher-tasks-v1.jsonl"
    )
    computational.add_argument(
        "--requests-output", default="data/generated/computational-teacher-requests-v1.jsonl"
    )
    computational.add_argument(
        "--causal-jobs-output", default="data/generated/computational-teacher-causal-v1.jsonl"
    )
    computational.add_argument(
        "--manifest-output", default="data/generated/computational-teacher-v1.manifest.json"
    )
    computational.add_argument("--count-per-family", type=int, default=1200)
    computational.add_argument("--seed", type=int, default=20260812)
    correction = subparsers.add_parser(
        "build-correction-training",
        help="build speculative-error/local-correction semantic teacher tasks",
    )
    correction.add_argument(
        "--tasks-output", default="data/generated/correction-teacher-tasks-v1.jsonl"
    )
    correction.add_argument(
        "--requests-output", default="data/generated/correction-teacher-requests-v1.jsonl"
    )
    correction.add_argument(
        "--causal-jobs-output", default="data/generated/correction-teacher-causal-v1.jsonl"
    )
    correction.add_argument(
        "--manifest-output", default="data/generated/correction-teacher-v1.manifest.json"
    )
    correction.add_argument("--count-per-family", type=int, default=1000)
    correction.add_argument("--seed", type=int, default=20260812)
    symbolic = subparsers.add_parser(
        "build-symbolic-training",
        help="build generated symbolic algebra/calculus semantic teacher tasks",
    )
    symbolic.add_argument(
        "--tasks-output", default="data/generated/symbolic-teacher-tasks-v1.jsonl"
    )
    symbolic.add_argument(
        "--requests-output", default="data/generated/symbolic-teacher-requests-v1.jsonl"
    )
    symbolic.add_argument(
        "--causal-jobs-output", default="data/generated/symbolic-teacher-causal-v1.jsonl"
    )
    symbolic.add_argument(
        "--manifest-output", default="data/generated/symbolic-teacher-v1.manifest.json"
    )
    symbolic.add_argument("--count-per-family", type=int, default=1200)
    symbolic.add_argument("--seed", type=int, default=20260812)
    self_identity = subparsers.add_parser(
        "build-self-identity-training",
        help="build deterministic CID model-identity and architecture self-knowledge training data",
    )
    self_identity.add_argument("--contract", default="configs/cid-self-identity-v1.contract.json")
    self_identity.add_argument(
        "--tasks-output", default="data/generated/self-identity-teacher-tasks-v1.jsonl"
    )
    self_identity.add_argument(
        "--plans-output", default="data/generated/self-identity-teacher-plans-v1.accepted.jsonl"
    )
    self_identity.add_argument(
        "--reviews-output", default="data/generated/self-identity-review-v1.jsonl"
    )
    self_identity.add_argument(
        "--trajectories-output", default="data/generated/self-identity-trajectories-v1.jsonl"
    )
    self_identity.add_argument(
        "--trajectory-manifest-output",
        default="data/generated/self-identity-trajectories-v1.manifest.json",
    )
    self_identity.add_argument(
        "--reference-manifest-output",
        default="data/generated/self-identity-reference-manifest-v1.json",
    )
    self_identity.add_argument("--count-per-family", type=int, default=80)
    self_identity.add_argument("--variants-per-task", type=int, default=2)
    self_identity.add_argument("--thought-capacity", type=int, default=8)
    self_identity.add_argument("--seed", type=int, default=20260813)
    multilingual = subparsers.add_parser(
        "build-multilingual-training",
        help="build a small multilingual and cross-lingual CID trajectory component",
    )
    multilingual.add_argument("--output-dir", default="data/generated/multilingual-v1")
    multilingual.add_argument("--zh-tasks", type=int, default=450)
    multilingual.add_argument("--en-zh-tasks", type=int, default=300)
    multilingual.add_argument("--ja-tasks", type=int, default=225)
    multilingual.add_argument("--es-tasks", type=int, default=225)
    multilingual.add_argument("--schedule-variants", type=int, default=2)
    multilingual.add_argument("--seed", type=int, default=20260813)
    composed = subparsers.add_parser(
        "build-composed-training",
        help="build mixed lookup/reasoning/calculator/symbolic CID trajectories",
    )
    composed.add_argument("--output-dir", default="data/generated")
    composed.add_argument(
        "--reference-manifest-output",
        default="data/composed-teacher-v1.reference-manifest.json",
    )
    composed.add_argument("--count-per-family", type=int, default=2000)
    composed.add_argument("--variants-per-task", type=int, default=2)
    composed.add_argument("--thought-capacity", type=int, default=8)
    composed.add_argument("--min-delay-steps", type=int, default=1)
    composed.add_argument("--max-delay-steps", type=int, default=4)
    composed.add_argument("--seed", type=int, default=20260813)
    restraint = subparsers.add_parser(
        "build-tool-restraint-training",
        help="derive natural tasks where tools are available but unnecessary",
    )
    restraint.add_argument(
        "--source-tasks", default="data/generated/public-teacher-tasks-v1.train.jsonl"
    )
    restraint.add_argument(
        "--source-plans", default="data/generated/public-teacher-plans-v1.accepted.jsonl"
    )
    restraint.add_argument("--output-dir", default="data/generated")
    restraint.add_argument(
        "--reference-manifest-output",
        default="data/tool-restraint-teacher-v1.reference-manifest.json",
    )
    restraint.add_argument("--count", type=int, default=6500)
    restraint.add_argument("--thought-capacity", type=int, default=8)
    restraint.add_argument("--seed", type=int, default=20260813)
    deep_restraint = subparsers.add_parser(
        "build-deep-tool-restraint-training",
        help="derive deep long-tail tasks where exposed external tools should remain unused",
    )
    deep_restraint.add_argument(
        "--source-tasks", default="data/generated/compositional-teacher-tasks-v1.jsonl"
    )
    deep_restraint.add_argument(
        "--source-plans",
        default="data/generated/compositional-teacher-plans-v1.accepted.jsonl",
    )
    deep_restraint.add_argument("--output-dir", default="data/generated/deep-tool-restraint-v1")
    deep_restraint.add_argument(
        "--reference-manifest-output",
        default="data/deep-tool-restraint-v1.reference-manifest.json",
    )
    deep_restraint.add_argument("--count-per-bucket", type=int, default=1000)
    deep_restraint.add_argument("--min-dependency-depth", type=int, default=8)
    deep_restraint.add_argument(
        "--capacity-buckets", type=int, nargs="+", default=[16, 32, 64, 128]
    )
    deep_restraint.add_argument("--seed", type=int, default=20260813)

    natural_interaction = subparsers.add_parser(
        "build-natural-interaction-training",
        help="derive grounded long-form natural retrieval trajectories with varied tool schemas",
    )
    natural_interaction.add_argument(
        "--public-tasks", default="data/generated/public-teacher-tasks-v1.train.jsonl"
    )
    natural_interaction.add_argument(
        "--public-plans", default="data/generated/public-teacher-plans-v1.accepted.jsonl"
    )
    natural_interaction.add_argument(
        "--interaction-tasks",
        default="data/generated/public-interaction-teacher-tasks-v1.train.jsonl",
    )
    natural_interaction.add_argument(
        "--interaction-plans",
        default="data/generated/public-interaction-teacher-plans-v1.accepted.jsonl",
    )
    natural_interaction.add_argument(
        "--output-dir", default="data/generated/natural-interaction-v1"
    )
    natural_interaction.add_argument(
        "--reference-manifest-output",
        default="data/natural-interaction-v1.reference-manifest.json",
    )
    natural_interaction.add_argument("--variants-per-task", type=int, default=2)
    natural_interaction.add_argument("--thought-capacity", type=int, default=8)
    natural_interaction.add_argument("--min-delay-steps", type=int, default=1)
    natural_interaction.add_argument("--max-delay-steps", type=int, default=4)
    natural_interaction.add_argument("--seed", type=int, default=20260813)

    natural_public = subparsers.add_parser(
        "build-natural-public-training",
        help="build train-only natural public CID tasks and grounded trajectories",
    )
    natural_public.add_argument(
        "--source",
        required=True,
        choices=("nq-open", "oasst1", "multidoc2dial", "qasper"),
    )
    natural_public.add_argument("--registry", default="configs/natural-public-datasets-v1.json")
    natural_public.add_argument("--output-dir", default=None)
    natural_public.add_argument("--reference-manifest-output", default=None)
    natural_public.add_argument("--exclude-trajectories", nargs="*", default=[])
    natural_public.add_argument("--cache-dir", default=None)
    natural_public.add_argument("--variants-per-task", type=int, default=2)
    natural_public.add_argument("--thought-capacity", type=int, default=8)
    natural_public.add_argument("--min-delay-steps", type=int, default=1)
    natural_public.add_argument("--max-delay-steps", type=int, default=4)
    natural_public.add_argument("--seed", type=int, default=20260814)

    surface = subparsers.add_parser(
        "build-surface-diverse-training",
        help="build surface-diversified replacements for template-heavy training components",
    )
    surface.add_argument(
        "--component",
        choices=(
            "composed",
            "long-horizon",
            "mechanism-v3",
            "computational-v3",
            "symbolic-v3",
            "correction-v3",
            "composed-v3",
            "long-horizon-v3",
            "logic-v3",
            "self-identity-v3",
            "multilingual-v3",
            "compositional-v3",
            "deep-restraint-v3",
            "logic-v4",
            "compositional-v4",
            "deep-restraint-v4",
        ),
        required=True,
    )
    surface.add_argument("--max-tasks", type=int)
    surface.add_argument("--seed", type=int, default=20260813)

    long_horizon = subparsers.add_parser(
        "build-long-horizon-training",
        help="build depth-4-to-6 dependent asynchronous read-only tool trajectories",
    )
    long_horizon.add_argument("--output-dir", default="data/generated/long-horizon-v1")
    long_horizon.add_argument(
        "--reference-manifest-output",
        default="data/long-horizon-teacher-v1.reference-manifest.json",
    )
    long_horizon.add_argument("--count-per-family", type=int, default=2000)
    long_horizon.add_argument("--variants-per-task", type=int, default=2)
    long_horizon.add_argument("--thought-capacity", type=int, default=12)
    long_horizon.add_argument("--min-delay-steps", type=int, default=1)
    long_horizon.add_argument("--max-delay-steps", type=int, default=5)
    long_horizon.add_argument("--seed", type=int, default=20260813)

    compositional = subparsers.add_parser(
        "build-compositional-training",
        help="build 8/16/32/64/128-slot compositional long-tail reasoning data and OOD probes",
    )
    compositional.add_argument("--output-dir", default="data/generated")
    compositional.add_argument("--seed", type=int, default=20260813)
    compositional.add_argument("--variants-per-task", type=int, default=2)
    compositional.add_argument("--probe-variants-per-task", type=int, default=1)

    prepare = subparsers.add_parser(
        "prepare-distillation",
        help="convert CID trajectories into timing-free teacher task/request JSONL",
    )
    prepare.add_argument("--data", required=True)
    prepare.add_argument("--tasks-output", required=True)
    prepare.add_argument("--requests-output", required=True)
    prepare.add_argument("--causal-jobs-output")
    compile_distillation = subparsers.add_parser(
        "compile-distillation",
        help="compile semantic teacher plans with independently randomized event schedules",
    )
    compile_distillation.add_argument("--tasks", required=True)
    compile_distillation.add_argument("--plans", required=True)
    compile_distillation.add_argument("--output", required=True)
    compile_distillation.add_argument("--thought-capacity", type=int, default=8)
    compile_distillation.add_argument("--min-delay-steps", type=int, default=1)
    compile_distillation.add_argument("--max-delay-steps", type=int, default=4)
    compile_distillation.add_argument("--variants-per-task", type=int, default=1)
    compile_distillation.add_argument("--seed", type=int, default=0)
    review = subparsers.add_parser(
        "review-distillation",
        help="quality-filter and deduplicate semantic teacher plans",
    )
    review.add_argument("--tasks", required=True)
    review.add_argument("--plans", required=True)
    review.add_argument("--accepted-plans-output", required=True)
    review.add_argument("--report-output", required=True)
    manifest = subparsers.add_parser(
        "dataset-manifest",
        help="write a deterministic manifest for a CID trajectory JSONL dataset",
    )
    manifest.add_argument("--data", required=True)
    manifest.add_argument("--output", required=True)
    migrate_v3 = subparsers.add_parser(
        "migrate-dataset-contract-v3",
        help="stream a trajectory JSONL into the neural-contract-v3 data ABI",
    )
    migrate_v3.add_argument("--data", required=True)
    migrate_v3.add_argument("--output", required=True)
    migrate_v3.add_argument("--manifest-output", required=True)
    validation_v3 = subparsers.add_parser(
        "build-contract-v3-validation",
        help="build a validation mix with OOD reasoning plus held-out synthetic tool interactions",
    )
    validation_v3.add_argument("--reasoning-source", required=True)
    validation_v3.add_argument("--output", required=True)
    validation_v3.add_argument("--manifest-output", required=True)
    validation_v3.add_argument("--examples", type=int, default=512)
    validation_v3.add_argument("--tool-examples", type=int, default=96)
    validation_v3.add_argument("--seed", type=int, default=20260829)
    migrate_v4 = subparsers.add_parser(
        "migrate-dataset-contract-v4",
        help="rematerialize trajectories for continuous answer-draft Display supervision",
    )
    migrate_v4.add_argument("--data", required=True)
    migrate_v4.add_argument("--output", required=True)
    migrate_v4.add_argument("--manifest-output", required=True)
    migrate_v4.add_argument("--curated-data")
    validation_v4 = subparsers.add_parser(
        "build-contract-v4-validation",
        help="build v4 OOD reasoning and held-out tool validation with Display audits",
    )
    validation_v4.add_argument("--reasoning-source", required=True)
    validation_v4.add_argument("--output", required=True)
    validation_v4.add_argument("--manifest-output", required=True)
    validation_v4.add_argument("--examples", type=int, default=512)
    validation_v4.add_argument("--tool-examples", type=int, default=96)
    validation_v4.add_argument("--curated-examples", type=int, default=48)
    validation_v4.add_argument("--seed", type=int, default=20260903)
    curated_v4 = subparsers.add_parser(
        "build-curated-v4-training",
        help="build the hand-authored v4 Display/TCT curriculum",
    )
    curated_v4.add_argument(
        "--output", default="data/generated/curated-v4/curated-v4-trajectories.jsonl"
    )
    curated_v4.add_argument(
        "--manifest-output",
        default="data/generated/curated-v4/curated-v4-trajectories.manifest.json",
    )
    curated_v4.add_argument("--count-per-family", type=int, default=48)
    curated_v4.add_argument("--seed", type=int, default=20260903)
    curated_v4.add_argument("--thought-capacity", type=int, default=8)
    curated_v4.add_argument("--training-weight", type=float, default=4.0)
    trajectory_mixture = subparsers.add_parser(
        "materialize-trajectory-mixture",
        help="verify and concatenate pinned CID trajectory components into one training JSONL",
    )
    trajectory_mixture.add_argument("--spec", required=True)
    trajectory_mixture.add_argument("--output", required=True)
    trajectory_mixture.add_argument("--manifest-output", required=True)
    training_audit = subparsers.add_parser(
        "audit-training-data",
        help="audit actual trainable transition mass and causal first-need invariants",
    )
    training_audit.add_argument("--data", required=True)
    training_audit.add_argument("--strict", action="store_true")
    public_pool = subparsers.add_parser(
        "build-public-task-pool",
        help="build the pinned public semantic-task pool from registered training splits",
    )
    public_pool.add_argument("--registry", default="configs/public-datasets.json")
    public_pool.add_argument("--output", default="data/generated/public-task-pool-v1.jsonl")
    public_pool.add_argument(
        "--manifest-output",
        default="data/generated/public-task-pool-v1.manifest.json",
    )
    public_distill = subparsers.add_parser(
        "prepare-public-distillation",
        help="convert the public semantic-task pool into teacher-ready CID tasks",
    )
    public_distill.add_argument("--data", default="data/generated/public-task-pool-v1.jsonl")
    public_distill.add_argument(
        "--tasks-output", default="data/generated/public-teacher-tasks-v1.train.jsonl"
    )
    public_distill.add_argument(
        "--requests-output", default="data/generated/public-teacher-requests-v1.train.jsonl"
    )
    public_distill.add_argument(
        "--manifest-output", default="data/generated/public-teacher-v1.train.manifest.json"
    )
    public_distill.add_argument(
        "--causal-jobs-output", default="data/generated/public-teacher-causal-v1.train.jsonl"
    )
    public_distill.add_argument("--split", choices=("train", "validation", "test"), default="train")
    public_distill.add_argument("--seed", type=int, default=20260809)
    public_distill.add_argument("--unnecessary-tool-fraction", type=float, default=0.10)
    wave_export = subparsers.add_parser(
        "teacher-wave-export",
        help="export the next causally visible teacher stage for each incomplete task",
    )
    wave_export.add_argument("--jobs", required=True)
    wave_export.add_argument("--state", required=True)
    wave_export.add_argument("--output", required=True)
    wave_export.add_argument("--max-requests", type=int)
    wave_import = subparsers.add_parser(
        "teacher-wave-import",
        help="validate and persist teacher responses for one exported causal wave",
    )
    wave_import.add_argument("--jobs", required=True)
    wave_import.add_argument("--requests", required=True)
    wave_import.add_argument("--responses", required=True)
    wave_import.add_argument("--state", required=True)
    wave_import.add_argument("--rejects-output")
    wave_finalize = subparsers.add_parser(
        "teacher-wave-finalize",
        help="assemble complete causal teacher state into TeacherPlan JSONL",
    )
    wave_finalize.add_argument("--tasks", required=True)
    wave_finalize.add_argument("--jobs", required=True)
    wave_finalize.add_argument("--state", required=True)
    wave_finalize.add_argument("--output", required=True)
    wave_status = subparsers.add_parser(
        "teacher-wave-status",
        help="summarize causal teacher production progress and next phases",
    )
    wave_status.add_argument("--jobs", required=True)
    wave_status.add_argument("--state", required=True)
    agent_checkout = subparsers.add_parser(
        "teacher-agent-checkout",
        help="stage a compact resumable causal-teacher batch for an interactive LSM agent",
    )
    agent_checkout.add_argument("--jobs", required=True)
    agent_checkout.add_argument("--state", required=True)
    agent_checkout.add_argument("--workspace", default=".cid/teacher-agent")
    agent_checkout.add_argument("--max-requests", type=int, default=8)
    agent_commit = subparsers.add_parser(
        "teacher-agent-commit",
        help="validate and persist responses from the current interactive teacher batch",
    )
    agent_commit.add_argument("--workspace", default=".cid/teacher-agent")
    stage_c_data = subparsers.add_parser(
        "prepare-stage-c-data", help="stream public chat SFT data without reasoning traces"
    )
    stage_c_data.add_argument("--output", required=True)
    stage_c_data.add_argument(
        "--dataset", default="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4"
    )
    stage_c_data.add_argument(
        "--splits", nargs="+",
        default=["chat", "instruction_following_for_response_length_control"],
    )
    stage_c_data.add_argument("--max-per-split", type=int, default=20000)
    stage_c_data.add_argument("--seed", type=int, default=42)
    la_data = subparsers.add_parser(
        "prepare-language-alignment-data",
        help="export deduplicated public instruction pairs with held-out validation",
    )
    la_data.add_argument("--model", required=True)
    la_data.add_argument("--dataset", default="mlabonne/open-perfectblend")
    la_data.add_argument("--output-dir", required=True)
    la_data.add_argument("--max-scan", type=int, default=60000)
    la_data.add_argument("--max-examples", type=int, default=2500)
    la_data.add_argument("--max-prompt-tokens", type=int, default=230)
    la_data.add_argument("--min-answer-tokens", type=int, default=6)
    la_data.add_argument("--max-answer-tokens", type=int, default=60)
    la_data.add_argument("--validation-fraction", type=float, default=0.06)
    la_data.add_argument("--seed", type=int, default=20261101)
    la = subparsers.add_parser(
        "train-language-alignment",
        help="pre-CID Backbone instruction alignment with masked diffusion",
    )
    la.add_argument("--model", required=True)
    la.add_argument("--data", required=True)
    la.add_argument("--validation-data")
    la.add_argument("--output-dir", required=True)
    la.add_argument("--native-teacher")
    la.add_argument("--distillation-weight", type=float, default=0.0)
    la.add_argument("--temperature", type=float, default=2.0)
    la.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    la.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    la.add_argument("--learning-rate", type=float, default=2e-5)
    la.add_argument("--grad-accum", type=int, default=4)
    la.add_argument("--grad-clip", type=float, default=1.0)
    la.add_argument("--max-steps", type=int, default=1000)
    la.add_argument("--max-examples", type=int)
    la.add_argument("--max-validation-examples", type=int, default=128)
    la.add_argument("--canvas-tokens", type=int, default=64)
    la.add_argument("--max-answer-tokens", type=int, default=192)
    la.add_argument("--min-mask-probability", type=float, default=0.2)
    la.add_argument("--save-every", type=int, default=250)
    la.add_argument("--log-every", type=int, default=10)
    la.add_argument("--seed", type=int, default=42)
    la.add_argument("--resume")
    la.add_argument("--canvas-buckets", default="64,128,192")
    la.add_argument("--eos-weight", type=float, default=0.8)
    la.add_argument("--zh-repeat", type=float, default=1.0)
    la.add_argument("--weight-decay", type=float, default=0.01)
    la.add_argument("--warmup-steps", type=int, default=100)
    la.add_argument("--lr-decay-steps", type=int, default=7000)
    la.add_argument("--min-lr-ratio", type=float, default=0.1)
    la.add_argument("--keep-last", type=int, default=2)
    la.add_argument("--max-mask-probability", type=float, default=1.0)
    la.add_argument("--full-mask-probability", type=float, default=0.0)
    la.add_argument("--teacher-native-mask-only", action="store_true")
    la_kl = subparsers.add_parser(
        "train-la-format-kl",
        help="prompt-only native teacher to CID format KL distillation; ignores dataset answers",
    )
    la_kl.add_argument("--model", required=True)
    la_kl.add_argument("--teacher", required=True)
    la_kl.add_argument("--data", required=True)
    la_kl.add_argument("--teacher-generations")
    la_kl.add_argument("--validation-data")
    la_kl.add_argument("--output-dir", required=True)
    la_kl.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    la_kl.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    la_kl.add_argument("--learning-rate", type=float, default=8e-6)
    la_kl.add_argument("--weight-decay", type=float, default=0.01)
    la_kl.add_argument("--grad-clip", type=float, default=1.0)
    la_kl.add_argument("--grad-accum", type=int, default=4)
    la_kl.add_argument("--max-steps", type=int, default=30000)
    la_kl.add_argument("--warmup-steps", type=int, default=250)
    la_kl.add_argument("--decay-steps", type=int, default=24000)
    la_kl.add_argument("--min-lr-ratio", type=float, default=0.1)
    la_kl.add_argument("--temperature", type=float, default=2.0)
    la_kl.add_argument("--canvas-buckets", default="64,128,192")
    la_kl.add_argument("--max-content-positions", type=int, default=16)
    la_kl.add_argument("--max-prompt-tokens", type=int, default=384)
    la_kl.add_argument("--pseudo-probability", type=float, default=0.65)
    la_kl.add_argument("--pseudo-full-mask-probability", type=float, default=0.4)
    la_kl.add_argument("--mask-min", type=float, default=0.25)
    la_kl.add_argument("--mask-max", type=float, default=0.9)
    la_kl.add_argument("--termination-weight", type=float, default=1.0)
    la_kl.add_argument("--save-every", type=int, default=2000)
    la_kl.add_argument("--log-every", type=int, default=250)
    la_kl.add_argument("--keep-last", type=int, default=3)
    la_kl.add_argument("--seed", type=int, default=20261102)
    la_kl.add_argument("--max-examples", type=int)
    la_kl.add_argument("--max-validation-examples", type=int, default=64)
    la_kl.add_argument("--resume")

    stage_c = subparsers.add_parser(
        "train-display", help="Stage C: frozen CID with Display-only low-rank diffusion SFT"
    )
    stage_c.add_argument("--data", required=True, help="prompt/answer or chat messages JSONL")
    stage_c.add_argument(
        "--language-sft", action="store_true",
        help="v1.2 language_sft: validate Display-only schema; never supervise TCT or tools",
    )
    stage_c.add_argument("--checkpoint", required=True, help="Stage B .pt or unified CID release")
    stage_c.add_argument("--checkpoint-kind", choices=("stage-b", "release"), default="release")
    stage_c.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Base")
    stage_c.add_argument("--output-dir", required=True)
    stage_c.add_argument("--device", choices=("auto", "cuda", "npu", "cpu"), default="auto")
    stage_c.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    stage_c.add_argument("--rank", type=int, default=32)
    stage_c.add_argument("--alpha", type=float)
    stage_c.add_argument("--epochs", type=int, default=1)
    stage_c.add_argument("--seed", type=int, default=42)
    stage_c.add_argument("--learning-rate", type=float, default=1e-4)
    stage_c.add_argument("--thought-steps", type=int, default=2)
    stage_c.add_argument("--max-answer-tokens", type=int, default=512)
    stage_c.add_argument("--max-examples", type=int)
    stage_c.add_argument("--max-steps", type=int, help="maximum optimizer steps for pilots")
    stage_c.add_argument(
        "--rollout-probability", type=float, default=0.75,
        help="fraction of batches supervised on native [prefix, EOS, latent tail] states",
    )
    stage_c.add_argument(
        "--continuation-tokens", type=int, default=16,
        help="supervised lookahead tokens after a live EOS boundary",
    )
    stage_c.add_argument("--log-every", type=int, default=20)
    stage_c.add_argument("--checkpoint-every", type=int, default=500)
    benchmark = subparsers.add_parser(
        "benchmark",
        help="run a neural CID checkpoint on deterministic replay trajectories",
    )
    benchmark.add_argument("--stage-c-adapter", help="optional Display-only Stage C checkpoint")
    benchmark.add_argument("--data", required=True)
    benchmark.add_argument("--checkpoint", required=True)
    benchmark.add_argument(
        "--checkpoint-kind",
        choices=("stage-a", "stage-b", "release"),
        default="stage-a",
    )
    benchmark.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Base")
    benchmark.add_argument("--output", required=True)
    benchmark.add_argument("--summary-output", required=True)
    benchmark.add_argument("--device", choices=("auto", "cuda", "npu", "cpu"), default="auto")
    benchmark.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help=(
            "backbone/compute dtype; Stage A CID modules remain FP32 and low-precision "
            "execution uses autocast to match the training contract"
        ),
    )
    policy_tuning = benchmark.add_argument_group("neural policy tuning")
    policy_tuning.add_argument("--denoising-steps", type=int, default=8)
    policy_tuning.add_argument(
        "--display-canvas-tokens",
        type=int,
        help=(
            "fixed physical Display capacity for every benchmark task; defaults to the "
            "checkpoint display_canvas_tokens and never depends on target-answer length"
        ),
    )
    policy_tuning.add_argument(
        "--preserve-stable-semantics",
        action="store_true",
        help="experimental: retain STABLE Thought semantics until new percept or reopen",
    )
    policy_tuning.add_argument(
        "--display-max-reveals-per-step", type=int, default=0,
        help="cap newly revealed Display tokens per denoising step; 0 disables",
    )
    policy_tuning.add_argument(
        "--display-ban-non-eos-specials", action="store_true",
        help="exclude non-EOS special tokens from generated Display content",
    )
    policy_tuning.add_argument(
        "--display-revision-fraction",
        type=float,
        default=DEFAULT_DISPLAY_REVISION_FRACTION,
    )
    policy_tuning.add_argument(
        "--display-revision-margin",
        type=float,
        default=DEFAULT_DISPLAY_REVISION_MARGIN,
    )
    policy_tuning.add_argument(
        "--display-repetition-score-multiplier",
        type=float,
        default=DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
        help=(
            "score multiplier for consecutive equal Display tokens adjacent to a candidate; "
            "left and right run lengths contribute to the exponent"
        ),
    )
    materializer_tuning = benchmark.add_argument_group("materialization tuning")
    materializer_tuning.add_argument(
        "--allocation-threshold", type=float, default=DEFAULT_ALLOCATION_THRESHOLD
    )
    materializer_tuning.add_argument(
        "--convergence-threshold", type=float, default=DEFAULT_CONVERGENCE_THRESHOLD
    )
    materializer_tuning.add_argument("--need-threshold", type=float, default=DEFAULT_NEED_THRESHOLD)
    materializer_tuning.add_argument(
        "--need-target-cell-threshold",
        type=float,
        default=DEFAULT_NEED_TARGET_CELL_THRESHOLD,
    )
    materializer_tuning.add_argument(
        "--need-target-display-threshold",
        type=float,
        default=DEFAULT_NEED_TARGET_DISPLAY_THRESHOLD,
    )
    materializer_tuning.add_argument(
        "--argument-presence-threshold",
        type=float,
        default=DEFAULT_ARGUMENT_PRESENCE_THRESHOLD,
    )
    materializer_tuning.add_argument(
        "--anchor-presence-threshold",
        type=float,
        default=DEFAULT_ANCHOR_PRESENCE_THRESHOLD,
    )
    materializer_tuning.add_argument(
        "--link-presence-threshold",
        type=float,
        default=DEFAULT_LINK_PRESENCE_THRESHOLD,
    )
    materializer_tuning.add_argument(
        "--retrieval-similarity-threshold",
        type=float,
        default=DEFAULT_RETRIEVAL_SIMILARITY_THRESHOLD,
    )
    materializer_tuning.add_argument(
        "--max-allocations-per-step",
        type=int,
        default=DEFAULT_MAX_ALLOCATIONS_PER_STEP,
    )
    materializer_tuning.add_argument(
        "--max-age-s", type=float, default=DEFAULT_MATERIALIZED_MAX_AGE_S
    )
    runtime_defaults = RuntimeConfig()
    runtime_tuning = benchmark.add_argument_group("runtime tuning")
    runtime_tuning.add_argument(
        "--replay-source-mode", choices=("scheduled-events", "snapshot"),
        default="scheduled-events", help="opt-in current-value deployment diagnostic"
    )
    runtime_tuning.add_argument("--max-steps", type=int, default=runtime_defaults.max_steps)
    runtime_tuning.add_argument(
        "--max-wall-time-s", type=float, default=runtime_defaults.max_wall_time_s
    )
    runtime_tuning.add_argument(
        "--binding-threshold", type=float, default=DEFAULT_BINDING_THRESHOLD
    )
    runtime_tuning.add_argument("--idle-yield-s", type=float, default=runtime_defaults.idle_yield_s)
    runtime_tuning.add_argument(
        "--trace-display",
        action="store_true",
        help=(
            "record per-model-step Display snapshots in trace events; disabled by default "
            "to avoid instrumentation overhead in latency/throughput benchmarks"
        ),
    )
    runtime_tuning.add_argument(
        "--reclamation-grace-steps",
        type=int,
        default=runtime_defaults.reclamation_grace_steps,
    )
    runtime_tuning.add_argument(
        "--reclamation-low-watermark",
        type=float,
        default=runtime_defaults.reclamation_low_watermark,
    )
    runtime_tuning.add_argument(
        "--reclamation-target-watermark",
        type=float,
        default=runtime_defaults.reclamation_target_watermark,
    )
    benchmark.add_argument("--max-examples", type=int)
    benchmark.add_argument("--progress-every", type=int, default=10)
    benchmark.add_argument("--shard-count", type=int, default=1)
    benchmark.add_argument("--shard-index", type=int, default=0)
    benchmark.add_argument("--seed", type=int, default=0)
    benchmark.add_argument("--seed-teacher-state", action="store_true")
    train = subparsers.add_parser(
        "train",
        help="run Stage A CID adapter training with a frozen diffusion backbone",
    )
    train.add_argument("--data", required=True)
    train.add_argument(
        "--language-sft-data",
        help="v1.2 Display-only language JSONL mixed into Stage A/B rollout windows",
    )
    train.add_argument(
        "--language-sft-token-fraction", type=float, default=0.20,
        help="fraction of estimated training tokens from language_sft (default: 0.20)",
    )
    train.add_argument(
        "--language-sft-max-prompt-tokens", type=int, default=1024,
        help="exclude overlong language_sft prompts before mixing",
    )
    train.add_argument(
        "--validation-data",
        help=(
            "optional held-out trajectory JSONL; when omitted, validation examples are "
            "taken from --data entries with metadata.split=validation"
        ),
    )
    train.add_argument(
        "--runtime-validation-examples",
        type=int,
        default=8,
        help=(
            "number of family-diverse held-out examples to run through the real CID runtime "
            "after each epoch; set to 0 to disable"
        ),
    )
    train.add_argument(
        "--runtime-validation-max-steps",
        type=int,
        default=24,
        help="per-case compute-step budget for end-to-end runtime validation",
    )
    train.add_argument(
        "--runtime-validation-max-wall-time-s",
        type=float,
        default=5.0,
        help="per-case wall-clock budget for end-to-end runtime validation",
    )
    train.add_argument("--output-dir", required=True)
    train.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Base")
    train.add_argument("--resume")
    train.add_argument(
        "--init-cid-checkpoint",
        help="Stage A weight-only warm start; reset optimizer and training cursor",
    )
    train.add_argument(
        "--warmstart-legacy-heads", action="store_true",
        help="with --init-cid-checkpoint, explicitly transfer legacy heads to cid-ordered",
    )
    train.add_argument("--device", choices=("auto", "cuda", "npu", "cpu"), default="auto")
    train.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--micro-batch-size", type=int, default=1)
    train.add_argument(
        "--physical-micro-batch-size",
        type=int,
        help=(
            "execution-only Stage A split that lowers peak memory while preserving logical "
            "micro-batch and checkpoint geometry"
        ),
    )
    train.add_argument(
        "--target-global-batch-size",
        type=int,
        help=(
            "target effective transition batch across all Stage A ranks; when set, gradient "
            "accumulation is recomputed from the current world size so clean epoch-boundary "
            "4/8-GPU resumes preserve batch semantics"
        ),
    )
    train.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        help=(
            "explicit Stage A accumulation override; takes precedence over "
            "--target-global-batch-size. When neither is set, the legacy default is 8"
        ),
    )
    train.add_argument(
        "--zero-redundancy-optimizer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="shard Stage A AdamW optimizer state across distributed ranks",
    )
    train.add_argument(
        "--cpu-gradient-stash-threshold-tokens",
        type=int,
        help=(
            "temporarily stash accumulated Stage A gradients on CPU when an input reaches "
            "this total thought+prompt+display token count"
        ),
    )
    train.add_argument(
        "--stage-a-activation-offload-threshold-tokens",
        type=int,
        default=512,
        help=(
            "offload bounded Stage A autograd-saved activation tensors to CPU when an "
            "input reaches this total thought+prompt+display token count"
        ),
    )
    train.add_argument(
        "--stage-a-activation-offload-budget-gib",
        type=float,
        help=(
            "override the Stage A activation-offload host budget in GiB; the default is "
            "8 GiB below 1024 total tokens and 12 GiB at or above 1024"
        ),
    )
    train.add_argument(
        "--stage-a-activation-offload-prefetch-depth",
        type=int,
        default=2,
        help="number of reverse-order saved activations prefetched during backward",
    )
    train.add_argument(
        "--stage-a-small-tensor-offload-threshold-tokens",
        type=int,
        default=0,
        help="on long inputs, also offload tensors below the usual 1 MiB saved-tensor threshold",
    )
    train.add_argument(
        "--stage-a-small-tensor-offload-kib",
        type=int,
        default=64,
        help="minimum tensor size in KiB for extra offload of long sequences",
    )
    train.add_argument(
        "--stage-a-async-activation-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="use cid-engine asynchronous pinned activation offload; disabled by default",
    )
    train.add_argument(
        "--stage-a-async-gradient-reduction",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="overlap Stage A final-backward gradient reduction; disabled by default",
    )
    train.add_argument(
        "--frozen-backbone-sharding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "FULL_SHARD the frozen Stage A transformer decoder with cid-engine; "
            "use only when inter-rank bandwidth makes parameter materialization worthwhile"
        ),
    )
    train.add_argument(
        "--selective-checkpoint-fraction",
        type=float,
        help="fraction of Stage A transformer layers to activation-checkpoint",
    )
    train.add_argument(
        "--selective-checkpoint-memory-budget-gib",
        type=float,
        help=(
            "derive the Stage A checkpointed-layer fraction from this activation-memory "
            "budget in GiB"
        ),
    )
    train.add_argument(
        "--selective-checkpoint-prompt-tokens",
        type=int,
        default=512,
        help="prompt-token estimate used by Stage A checkpoint memory budgeting",
    )
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--warmup-steps", type=int, default=0)
    train.add_argument("--lr-decay-steps", type=int, default=0)
    train.add_argument("--min-learning-rate-ratio", type=float, default=0.1)
    train.add_argument(
        "--attention-query-chunk-size",
        type=int,
        help="query-token chunk size for exact LLaDA-MoE SDPA evaluation",
    )
    train.add_argument(
        "--mlp-chunk-size",
        type=int,
        help="token chunk size for exact frozen-backbone MLP evaluation",
    )
    train.add_argument(
        "--mlp-chunk-min-tokens",
        type=int,
        default=0,
        help="use full-sequence MLP for inputs at or below this length; chunk only longer inputs",
    )
    train.add_argument(
        "--norm-chunk-size",
        type=int,
        help="token chunk size for exact frozen-backbone RMSNorm evaluation",
    )
    train.add_argument(
        "--timestep-min",
        type=float,
        default=0.05,
        help="minimum sampled Display diffusion timestep; TCT thought noise comes from cell state",
    )
    train.add_argument(
        "--timestep-max",
        type=float,
        default=1.0,
        help="maximum sampled Display diffusion timestep; TCT thought noise comes from cell state",
    )
    train.add_argument("--rollout-horizon", type=int, default=3)
    train.add_argument(
        "--flatten-teacher-forcing-horizon",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "fuse dependency-free Stage A rollout offsets during pure teacher forcing while "
            "preserving each physical micro-batch loss normalization"
        ),
    )
    train.add_argument(
        "--rollout-allocation-threshold",
        type=float,
        default=DEFAULT_ALLOCATION_THRESHOLD,
        help="allocation threshold used by closed-loop training rollouts",
    )
    train.add_argument(
        "--rollout-max-allocations-per-step",
        type=int,
        default=DEFAULT_MAX_ALLOCATIONS_PER_STEP,
        help="maximum new cognitive cells materialized by one training rollout step",
    )
    train.add_argument(
        "--rollout-display-repetition-score-multiplier",
        type=float,
        default=DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
        help=(
            "score multiplier for consecutive equal Display tokens adjacent to a candidate during "
            "closed-loop rollout; left and right run lengths contribute to the exponent"
        ),
    )
    train.add_argument(
        "--semantic-pooling",
        choices=("mean-v1", "order-aware-v2"),
        default="order-aware-v2",
        help="TCT semantic pooling contract; order-aware-v2 preserves token order",
    )
    train.add_argument("--teacher-forcing-epochs", type=int, default=1)
    train.add_argument("--rollout-ramp-epochs", type=int, default=2)
    train.add_argument("--thought-capacity", type=int, default=128)
    train.add_argument(
        "--display-initialization",
        choices=("legacy", "window", "preallocated"), default=None,
        help="Preallocated for ordered protocols or identity-preserving; otherwise legacy",
    )
    train.add_argument("--thought-tokens", type=int, default=0)
    train.add_argument(
        "--ordered-preserve-backbone-dtype", action="store_true",
        help=(
            "opt in to native decoder input dtype preservation for cid-ordered; "
            "legacy checkpoints are unchanged"
        ),
    )
    train.add_argument("--identity-initial-mask-tokens", type=int, default=8)
    train.add_argument(
        "--interaction-architecture",
        choices=("joint", "identity-preserving"),
        default="joint",
        help="Original joint inputs or native-language-preserving single-pass CID",
    )
    train.add_argument("--max-display-tokens", type=int, default=1536)
    train.add_argument("--display-canvas-tokens", type=int, default=64)
    train.add_argument(
        "--backbone-protocol",
        choices=("cid", "cid-answer", "lfm-native", "cid-ordered"),
        default="cid",
    )
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--max-examples", type=int)
    train.add_argument("--max-validation-examples", type=int)
    train.add_argument("--no-shuffle", action="store_true")
    train.add_argument("--log-every-steps", type=int, default=100)
    train.add_argument("--checkpoint-every-steps", type=int, default=5000)
    train.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    train_full = subparsers.add_parser(
        "train-full",
        help="run Stage B full-parameter diffusion-backbone training with FSDP FULL_SHARD",
    )
    train_full.add_argument("--data", required=True)
    train_full.add_argument("--native-revision-course")
    train_full.add_argument("--native-revision-course-sha256")
    train_full.add_argument("--native-revision-course-lineage")
    train_full.add_argument("--native-revision-course-lineage-sha256")
    train_full.add_argument("--native-revision-course-weight", type=float, default=0.25)
    train_full.add_argument("--native-need-route-index")
    train_full.add_argument("--native-need-route-index-sha256")
    train_full.add_argument("--native-need-route-weight", type=float, default=0.25)
    train_full.add_argument(
        "--native-aux-prefix-replay-transitions-per-aux", type=int, default=0,
        help="opt-in deterministic early auxiliary interleave, single rank/microbatch only",
    )
    train_full.add_argument(
        "--native-aux-prefix-expected-order-sha256",
        help="optional predeclared exact full epoch-one ordering SHA256",
    )
    train_full.add_argument(
        "--language-sft-data",
        help="v1.2 Display-only language JSONL mixed into Stage A/B rollout windows",
    )
    train_full.add_argument(
        "--language-sft-token-fraction", type=float, default=0.20,
        help="fraction of estimated training tokens from language_sft (default: 0.20)",
    )
    train_full.add_argument(
        "--language-sft-max-prompt-tokens", type=int, default=1024,
        help="exclude overlong language_sft prompts before mixing",
    )
    train_full.add_argument(
        "--validation-data",
        help=(
            "optional held-out trajectory JSONL; when omitted, validation examples are "
            "taken from --data entries with metadata.split=validation"
        ),
    )
    train_full.add_argument("--output-dir", required=True)
    train_full.add_argument("--model", default="GSAI-ML/iLLaDA-8B-Base")
    train_full.add_argument(
        "--device",
        choices=("auto", "cuda", "npu", "cpu"),
        default="auto",
        help="Stage B compute device; auto prefers CUDA, then Ascend NPU, then CPU",
    )
    train_full.add_argument(
        "--allow-single-compact-cuda",
        action="store_true",
        help="opt in to one CUDA rank for compact LFM2 only (at least 20 GiB GPU memory)",
    )
    train_full.add_argument("--resume")
    train_full.add_argument("--init-cid-checkpoint")
    train_full.add_argument(
        "--warmstart-legacy-heads", action="store_true",
        help="with --init-cid-checkpoint, explicitly transfer legacy heads to cid-ordered",
    )
    train_full.add_argument(
        "--init-stage-b-checkpoint",
        help="initialize weights only from a sharded Stage B checkpoint; start a new optimizer",
    )
    train_full.add_argument("--dtype", choices=("bf16",), default="bf16")
    train_full.add_argument(
        "--stage-b-init-timeout-seconds",
        type=int,
        default=1800,
        help="collective timeout for serial checkpoint loading before training",
    )
    train_full.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="target total Stage B epochs, including epochs restored by --resume",
    )
    train_full.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="peak CID-module learning rate; backbone LR is scaled separately",
    )
    train_full.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=0.25,
        help="backbone LR multiplier; default keeps the Stage B backbone peak at 5e-6",
    )
    train_full.add_argument(
        "--embedding-lr-scale",
        type=float,
        help=(
            "optional input/output embedding LR multiplier; when omitted embeddings use "
            "the backbone LR scale"
        ),
    )
    train_full.add_argument("--weight-decay", type=float, default=0.01)
    train_full.add_argument(
        "--micro-batch-size",
        type=int,
        help=(
            "per-rank rollout micro-batch; auto-selects 4 for compact LFM2 on >=40 GiB CUDA "
            "and 1 for the memory-safe profile"
        ),
    )
    train_full.add_argument(
        "--target-global-batch-size",
        type=int,
        default=32,
        help="target transition batch; ignored when gradient accumulation is explicit",
    )
    train_full.add_argument("--gradient-accumulation-steps", type=int)
    train_full.add_argument(
        "--mlp-chunk-size",
        type=int,
        help=(
            "token chunk size for exact backbone MLP evaluation; auto-selects 512 for the "
            "compact high-memory profile and 256 otherwise"
        ),
    )
    train_full.add_argument(
        "--norm-chunk-size",
        type=int,
        help=(
            "token chunk size for exact backbone RMSNorm evaluation; auto-selects 1024 for the "
            "compact high-memory profile and 256 otherwise"
        ),
    )
    train_full.add_argument("--warmup-ratio", type=float, default=0.01)
    train_full.add_argument(
        "--lr-schedule",
        choices=("cosine", "wsd-linear"),
        default="wsd-linear",
    )
    train_full.add_argument(
        "--wsd-decay-ratio",
        type=float,
        default=0.1,
        help="fraction of Stage B reserved for the final linear decay under wsd-linear",
    )
    train_full.add_argument("--min-learning-rate-ratio", type=float, default=0.1)
    train_full.add_argument("--max-grad-norm", type=float, default=1.0)
    train_full.add_argument(
        "--timestep-min",
        type=float,
        default=0.05,
        help="minimum sampled Display diffusion timestep; TCT thought noise comes from cell state",
    )
    train_full.add_argument(
        "--timestep-max",
        type=float,
        default=1.0,
        help="maximum sampled Display diffusion timestep; TCT thought noise comes from cell state",
    )
    train_full.add_argument("--rollout-horizon", type=int, default=3)
    train_full.add_argument(
        "--rollout-allocation-threshold",
        type=float,
        default=DEFAULT_ALLOCATION_THRESHOLD,
        help="allocation threshold used by closed-loop training rollouts",
    )
    train_full.add_argument(
        "--rollout-max-allocations-per-step",
        type=int,
        default=DEFAULT_MAX_ALLOCATIONS_PER_STEP,
        help="maximum new cognitive cells materialized by one training rollout step",
    )
    train_full.add_argument(
        "--rollout-display-repetition-score-multiplier",
        type=float,
        default=DEFAULT_DISPLAY_REPETITION_SCORE_MULTIPLIER,
        help=(
            "score multiplier for consecutive equal Display tokens adjacent to a candidate during "
            "closed-loop rollout; left and right run lengths contribute to the exponent"
        ),
    )
    train_full.add_argument(
        "--semantic-pooling",
        choices=("mean-v1", "order-aware-v2"),
        default="order-aware-v2",
        help="must match the Stage A checkpoint semantic pooling contract",
    )
    train_full.add_argument("--teacher-forcing-epochs", type=int, default=0)
    train_full.add_argument("--rollout-ramp-epochs", type=int, default=0)
    train_full.add_argument("--thought-capacity", type=int, default=128)
    train_full.add_argument(
        "--display-initialization",
        choices=("legacy", "window", "preallocated"), default=None,
        help="Preallocated for ordered protocols or identity-preserving; otherwise legacy",
    )
    train_full.add_argument("--thought-tokens", type=int, default=0)
    train_full.add_argument(
        "--ordered-preserve-backbone-dtype", action="store_true",
        help=(
            "opt in to native decoder input dtype preservation for cid-ordered; "
            "legacy checkpoints are unchanged"
        ),
    )
    train_full.add_argument("--identity-initial-mask-tokens", type=int, default=8)
    train_full.add_argument(
        "--interaction-architecture",
        choices=("joint", "identity-preserving"),
        default="joint",
        help="Original joint inputs or native-language-preserving single-pass CID",
    )
    train_full.add_argument("--max-display-tokens", type=int, default=1536)
    train_full.add_argument("--display-canvas-tokens", type=int, default=64)
    train_full.add_argument(
        "--display-canvas-slack-max",
        type=int,
        default=1,
        help=(
            "maximum random canvas-to-minimum-capacity ratio during teacher-forced "
            "training; 1 preserves the legacy tight-canvas distribution"
        ),
    )
    train_full.add_argument(
        "--display-canvas-slack-limit",
        type=int,
        default=256,
        help="absolute capacity limit for surplus-canvas sampling (default: 256)",
    )
    train_full.add_argument(
        "--backbone-protocol",
        choices=("cid", "cid-answer", "lfm-native", "cid-ordered"),
        default="cid",
    )
    train_full.add_argument(
        "--freeze-backbone", action="store_true",
        help="keep the original pretrained language backbone frozen during Stage B",
    )
    train_full.add_argument("--seed", type=int, default=0)
    train_full.add_argument("--max-examples", type=int)
    train_full.add_argument("--max-validation-examples", type=int)
    train_full.add_argument("--no-shuffle", action="store_true")
    train_full.add_argument("--log-every-steps", type=int, default=100)
    train_full.add_argument("--checkpoint-every-steps", type=int, default=2500)
    train_full.add_argument(
        "--fsdp-cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "offload FSDP parameter/gradient shards and optimizer state to host memory; "
            "intended for 24 GB GPUs and disabled by default"
        ),
    )
    train_full.add_argument(
        "--fsdp-no-sync-accumulation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "accumulate Stage B FSDP gradients under no_sync and synchronize only on the "
            "optimizer-step boundary; uses more GPU memory to reduce communication/offload"
        ),
    )
    train_full.add_argument(
        "--fsdp-aggressive-prefetch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "use BACKWARD_PRE plus forward prefetch and disable the FSDP all-gather rate "
            "limiter; intended for configurations with spare accelerator memory"
        ),
    )
    train_full.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "activation checkpointing policy; auto-disables it for compact LFM2 on >=40 GiB "
            "CUDA and enables it for the memory-safe profile"
        ),
    )
    args = parser.parse_args()
    if args.command == "demo":
        asyncio.run(_run_demo())
    elif args.command == "generate-synthetic":
        _generate_synthetic(args)
    elif args.command == "build-computational-training":
        _build_computational_training(args)
    elif args.command == "build-correction-training":
        _build_correction_training(args)
    elif args.command == "build-symbolic-training":
        _build_symbolic_training(args)
    elif args.command == "build-self-identity-training":
        _build_self_identity_training(args)
    elif args.command == "build-multilingual-training":
        _build_multilingual_training(args)
    elif args.command == "build-composed-training":
        _build_composed_training(args)
    elif args.command == "build-tool-restraint-training":
        _build_tool_restraint_training(args)
    elif args.command == "build-deep-tool-restraint-training":
        _build_deep_tool_restraint_training(args)
    elif args.command == "build-natural-interaction-training":
        _build_natural_interaction_training(args)
    elif args.command == "build-natural-public-training":
        _build_natural_public_training(args)
    elif args.command == "build-surface-diverse-training":
        _build_surface_diverse_training(args)
    elif args.command == "build-long-horizon-training":
        _build_long_horizon_training(args)
    elif args.command == "build-compositional-training":
        _build_compositional_training(args)

    elif args.command == "prepare-distillation":
        _prepare_distillation(args)
    elif args.command == "compile-distillation":
        _compile_distillation(args)
    elif args.command == "review-distillation":
        _review_distillation(args)
    elif args.command == "dataset-manifest":
        _dataset_manifest(args)
    elif args.command == "migrate-dataset-contract-v3":
        _migrate_dataset_contract_v3(args)
    elif args.command == "build-contract-v3-validation":
        _build_contract_v3_validation(args)
    elif args.command == "migrate-dataset-contract-v4":
        _migrate_dataset_contract_v4(args)
    elif args.command == "build-contract-v4-validation":
        _build_contract_v4_validation(args)
    elif args.command == "build-curated-v4-training":
        _build_curated_v4_training(args)
    elif args.command == "materialize-trajectory-mixture":
        _materialize_trajectory_mixture(args)
    elif args.command == "audit-training-data":
        _audit_training_data(args)
    elif args.command == "build-public-task-pool":
        _build_public_task_pool(args)
    elif args.command == "prepare-public-distillation":
        _prepare_public_distillation(args)
    elif args.command == "teacher-wave-export":
        _teacher_wave_export(args)
    elif args.command == "teacher-wave-import":
        _teacher_wave_import(args)
    elif args.command == "teacher-wave-finalize":
        _teacher_wave_finalize(args)
    elif args.command == "teacher-wave-status":
        _teacher_wave_status(args)
    elif args.command == "teacher-agent-checkout":
        _teacher_agent_checkout(args)
    elif args.command == "teacher-agent-commit":
        _teacher_agent_commit(args)
    elif args.command == "benchmark":
        _benchmark(args)
    elif args.command == "train":
        _train_stage_a(args)
    elif args.command == "train-full":
        _train_stage_b(args)
    elif args.command == "prepare-language-alignment-data":
        from cid.language_alignment import prepare_la_data

        stats = prepare_la_data(
            model=args.model, dataset=args.dataset, output_dir=args.output_dir,
            max_scan=args.max_scan, max_examples=args.max_examples,
            max_prompt_tokens=args.max_prompt_tokens,
            min_answer_tokens=args.min_answer_tokens,
            max_answer_tokens=args.max_answer_tokens,
            validation_fraction=args.validation_fraction, seed=args.seed,
        )
        print(json.dumps(stats, ensure_ascii=False))
    elif args.command == "train-language-alignment":
        from cid.la_training import train_language_alignment_v2

        train_language_alignment_v2(args)
    elif args.command == "train-la-format-kl":
        from cid.la_format_kl import train_prompt_only_format_kl

        train_prompt_only_format_kl(args)
    elif args.command == "train-display":
        from cid.stage_c import train_stage_c

        train_stage_c(args)
    elif args.command == "prepare-stage-c-data":
        from cid.stage_c import export_nemotron_sft

        counts = export_nemotron_sft(
            args.output, dataset=args.dataset, splits=args.splits,
            max_per_split=args.max_per_split, seed=args.seed,
        )
        print(counts)


if __name__ == "__main__":
    main()
