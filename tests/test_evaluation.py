from __future__ import annotations

import asyncio
import threading
import time

import cid.evaluation as evaluation_module
from cid.contracts import FreshnessDemand, InformationNeed, ModelContext, ModelUpdate
from cid.data import ExternalEvent, TrajectoryExample
from cid.evaluation import (
    build_replay_registry,
    display_exact_match,
    evaluate_runtime_result,
    run_replay_case,
    summarize_evaluations,
)
from cid.grounding import ObjectRef
from cid.runtime import CIDRuntime, RuntimeConfig, SourceRegistry, StaticMappingSource
from cid.state import CognitiveField, DisplayCanvas


def test_display_exact_match_ignores_harmless_surface_variation() -> None:
    assert display_exact_match(
        " Shorten the time spent taking a shower",
        "Shorten the time spent taking a shower.",
    )
    assert display_exact_match(
        "Volvox colonies produce gametes.",
        "Volvox colonies produce gametes.",
    )
    assert display_exact_match(
        "They would be unable to survive",
        "They would be unable to survive.",
    )
    assert display_exact_match("answer!?", "answer")
    assert display_exact_match("north  west", "north west")


def test_display_exact_match_preserves_semantic_surface_differences() -> None:
    assert not display_exact_match("velocity", "acceleration")
    assert not display_exact_match("US", "us")
    assert not display_exact_match("north-west", "north west")
    assert not display_exact_match("Answer: yes", "yes")


class EvaluationPolicy:
    def __init__(self, cell_id: str) -> None:
        self.cell_id = cell_id

    def step(self, context: ModelContext) -> ModelUpdate:
        time.sleep(0.004)
        arguments = {} if context.step == 0 else {"key": "latency_ms"}
        need = InformationNeed(
            need_id="latency",
            source_scores={"docs": 1.0},
            arguments=arguments,
            confidence=1.0,
            target_cells=(ObjectRef.cell(self.cell_id),),
        )
        if context.percepts:
            return ModelUpdate(
                thought=context.thought.advance(context.thought.cells),
                display=context.display.advance((37,)),
                needs=(need,),
                converged=True,
            )
        return ModelUpdate(
            thought=context.thought.advance(context.thought.cells),
            display=context.display.advance(context.display.token_ids),
            needs=(need,),
        )


class ReplayPolicy:
    def __init__(self, cell_id: str) -> None:
        self.cell_id = cell_id

    def step(self, context: ModelContext) -> ModelUpdate:
        need = InformationNeed(
            need_id="counter",
            source_scores={"counter": 1.0},
            arguments={"key": "value"},
            confidence=1.0,
            freshness=FreshnessDemand.ALWAYS,
            target_cells=(ObjectRef.cell(self.cell_id),),
        )
        percept = context.percepts[0] if context.percepts else None
        if percept is not None and percept.observation.version == "v2":
            return ModelUpdate(
                thought=context.thought.advance(context.thought.cells),
                display=context.display.advance((int(percept.observation.value),)),
                needs=(need,),
                converged=True,
            )
        return ModelUpdate(
            thought=context.thought.advance(context.thought.cells),
            display=context.display.advance(context.display.token_ids),
            needs=(need,),
        )


async def test_runtime_evaluation_tracks_latency_freshness_and_display() -> None:
    sources = SourceRegistry()
    sources.register(StaticMappingSource("docs", {"latency_ms": 37}, delay_s=0.006))
    field, cell_id = CognitiveField.empty(capacity=2, width=4).allocate()
    runtime = CIDRuntime(
        sources,
        RuntimeConfig(max_steps=12, idle_yield_s=0.002),
    )
    result = await runtime.run(
        EvaluationPolicy(cell_id),
        thought=field,
        display=DisplayCanvas.masked(length=1, mask_token_id=-1),
    )
    example = TrajectoryExample(
        example_id="eval-1",
        prompt="Return the documented latency.",
        target_display="37",
        source_descriptors=(
            {
                "name": "docs",
                "description": "documentation",
                "arguments": ({"name": "key", "required": True},),
            },
        ),
        events=(
            ExternalEvent(
                source="docs",
                value=37,
                arrival_step=2,
                version="static:latency_ms",
                arguments={"key": "latency_ms"},
            ),
        ),
    )

    evaluation = evaluate_runtime_result(result, example, expected_display_ids=(37,))

    assert evaluation.converged
    assert evaluation.exact_display is True
    assert evaluation.observation_coverage == 1.0
    assert evaluation.fresh_observations == 1
    assert evaluation.stale_observations == 0
    assert evaluation.missing_observations == 0
    assert evaluation.interaction.mean_latent_to_executable_steps == 1.0
    assert evaluation.interaction.mean_binding_to_observation_steps >= 0.0
    assert evaluation.interaction.mean_observation_to_projection_steps >= 0.0

    stale_example = TrajectoryExample(
        example_id="eval-stale",
        prompt=example.prompt,
        target_display="38",
        source_descriptors=example.source_descriptors,
        events=(
            ExternalEvent(
                source="docs",
                value=38,
                arrival_step=2,
                version="newer:latency_ms",
                arguments={"key": "latency_ms"},
            ),
        ),
    )
    stale = evaluate_runtime_result(result, stale_example)
    assert stale.fresh_observations == 0
    assert stale.stale_observations == 1
    assert stale.stale_observation_rate == 1.0

    summary = summarize_evaluations((evaluation, stale))
    assert summary.tasks == 2
    assert summary.convergence_rate == 1.0
    assert summary.exact_display_tasks == 1
    assert summary.exact_display_accuracy == 1.0
    assert summary.observation_coverage == 1.0
    assert summary.stale_observation_rate == 0.5
    assert summary.external_refreshes == 2
    assert summary.tool_calls_completed == 2
    assert summary.total_runtime_wall_time_s > 0
    assert 0 < summary.tool_wait_ratio <= 1
    assert 0 < summary.latency_hidden_ratio <= 1
    assert summary.tool_latency_p95_s > 0
    assert summary.peak_tool_concurrency == 1


async def test_replay_runner_delivers_dataset_events_on_exact_runtime_steps() -> None:
    example = TrajectoryExample(
        example_id="replay-dynamic",
        prompt="Return the latest counter value.",
        target_display="2",
        source_descriptors=(
            {
                "name": "counter",
                "description": "versioned counter",
                "arguments": ({"name": "key", "required": True},),
                "cacheable": False,
                "dynamic": True,
                "versioned": True,
            },
        ),
        events=(
            ExternalEvent(
                source="counter",
                value=1,
                arrival_step=2,
                version="v1",
                arguments={"key": "value"},
            ),
            ExternalEvent(
                source="counter",
                value=2,
                arrival_step=4,
                version="v2",
                arguments={"key": "value"},
            ),
        ),
    )
    field, cell_id = CognitiveField.empty(capacity=2, width=4).allocate()

    replay = await run_replay_case(
        ReplayPolicy(cell_id),
        example,
        thought=field,
        display=DisplayCanvas.masked(length=1, mask_token_id=-1),
        expected_display_ids=(2,),
        runtime_config=RuntimeConfig(max_steps=8),
    )

    observation_runtime_steps = [
        event.payload["runtime_step"]
        for event in replay.runtime.trace.events
        if event.kind == "binding_observation_updated"
    ]
    assert observation_runtime_steps == [2, 4]
    assert replay.evaluation.converged
    assert replay.evaluation.exact_display is True
    assert replay.evaluation.fresh_observations == 1
    assert replay.evaluation.stale_observations == 0
    assert replay.evaluation.interaction.mean_observation_to_projection_steps == 0.0


def _workspace_example() -> TrajectoryExample:
    return TrajectoryExample(
        example_id="workspace-retrieval",
        prompt="Were Scott Derrickson and Ed Wood of the same nationality?",
        target_display="yes",
        source_descriptors=(
            {
                "name": "workspace_search",
                "description": "search task-local documents",
                "arguments": ({"name": "query", "kind": "string", "required": True},),
            },
            {
                "name": "workspace_read",
                "description": "read a task-local document",
                "arguments": (
                    {"name": "resource_id", "kind": "string", "required": True},
                ),
            },
        ),
        metadata={
            "benchmark_workspace_documents": [
                {
                    "resource_id": "doc-00",
                    "title": "Vegetable gardening",
                    "sentences": ["Gardening is the practice of growing plants."],
                },
                {
                    "resource_id": "doc-01",
                    "title": "Scott Derrickson",
                    "sentences": ["Scott Derrickson is an American director."],
                },
                {
                    "resource_id": "doc-02",
                    "title": "Ed Wood",
                    "sentences": ["Ed Wood was an American filmmaker."],
                },
            ],
            "benchmark_supporting_resource_ids": ["doc-01", "doc-02"],
            "benchmark_workspace_search_top_k": 2,
            "benchmark_workspace_latency_steps": 2,
        },
    )


async def test_task_local_workspace_defaults_to_zero_artificial_latency() -> None:
    example = _workspace_example()
    example = TrajectoryExample(
        example_id=example.example_id,
        prompt=example.prompt,
        target_display=example.target_display,
        source_descriptors=example.source_descriptors,
        metadata={
            key: value
            for key, value in example.metadata.items()
            if key != "benchmark_workspace_latency_steps"
        },
    )
    registry = build_replay_registry(example)
    search = registry.get("workspace_search")
    registry.advance_runtime_step(0)
    observation = await search.read({"query": "Scott Derrickson"})
    assert registry.next_runtime_step() is None
    assert observation.value[0]["resource_id"] == "doc-01"


async def test_task_local_workspace_accepts_non_gold_search_queries_and_reads() -> None:
    registry = build_replay_registry(_workspace_example())
    search = registry.get("workspace_search")
    read = registry.get("workspace_read")

    registry.advance_runtime_step(0)
    search_task = asyncio.create_task(
        search.read({"query": "American director Derrickson nationality"})
    )
    await asyncio.sleep(0)
    assert registry.next_runtime_step() == 2
    registry.advance_runtime_step(2)
    search_observation = await search_task
    assert search_observation.value[0] == {
        "resource_id": "doc-01",
        "title": "Scott Derrickson",
    }

    read_task = asyncio.create_task(read.read({"resource_id": "doc-02"}))
    await asyncio.sleep(0)
    assert registry.next_runtime_step() == 4
    registry.advance_runtime_step(4)
    read_observation = await read_task
    assert read_observation.value["title"] == "Ed Wood"
    assert "American filmmaker" in read_observation.value["sentences"][0]


async def test_task_local_workspace_invalid_read_returns_error_instead_of_hanging() -> None:
    registry = build_replay_registry(_workspace_example())
    read = registry.get("workspace_read")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(read.read({"resource_id": "doc-does-not-exist"}))
    await asyncio.sleep(0)
    registry.advance_runtime_step(2)
    observation = await task
    assert observation.value == {
        "resource_id": "doc-does-not-exist",
        "error": "resource_not_found",
    }


def _live_math_example() -> TrajectoryExample:
    return TrajectoryExample(
        example_id="live-math-tools",
        prompt="Use the available math tools.",
        target_display="done",
        source_descriptors=(
            {
                "name": "calculator",
                "description": "evaluate a deterministic numeric expression",
                "arguments": ({"name": "expression", "kind": "string", "required": True},),
            },
            {
                "name": "symbolic_math",
                "description": "perform exact symbolic algebra or calculus",
                "arguments": (
                    {"name": "operation", "kind": "string", "required": True},
                    {"name": "expression", "kind": "string", "required": True},
                    {"name": "variables", "kind": "string", "required": True},
                ),
            },
        ),
        metadata={
            "benchmark_live_tools": ["calculator", "symbolic_math"],
            "benchmark_live_tool_latency_steps": 1,
        },
    )


async def test_local_tool_cpu_work_runs_off_event_loop(monkeypatch) -> None:
    event_loop_thread = threading.get_ident()
    worker_threads: list[int] = []

    def fake_calculator(expression: str) -> str:
        worker_threads.append(threading.get_ident())
        return expression

    monkeypatch.setattr(evaluation_module, "_evaluate_calculator", fake_calculator)
    registry = build_replay_registry(_live_math_example())
    calculator = registry.get("calculator")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(calculator.read({"expression": "1+1"}))
    await asyncio.sleep(0)
    registry.advance_runtime_step(1)
    observation = await task

    assert observation.value == "1+1"
    assert worker_threads
    assert all(thread_id != event_loop_thread for thread_id in worker_threads)


async def test_workspace_search_cpu_work_runs_off_event_loop(monkeypatch) -> None:
    event_loop_thread = threading.get_ident()
    worker_threads: list[int] = []

    def fake_rank(query, documents, *, top_k):
        worker_threads.append(threading.get_ident())
        return ({"resource_id": "doc-01", "title": query},)

    monkeypatch.setattr(evaluation_module, "_rank_workspace_documents", fake_rank)
    example = _workspace_example()
    registry = build_replay_registry(example)
    search = registry.get("workspace_search")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(search.read({"query": "Scott Derrickson"}))
    await asyncio.sleep(0)
    registry.advance_runtime_step(2)
    observation = await task

    assert observation.value[0]["resource_id"] == "doc-01"
    assert worker_threads
    assert all(thread_id != event_loop_thread for thread_id in worker_threads)


async def test_live_calculator_source_defaults_to_zero_artificial_latency() -> None:
    example = TrajectoryExample(
        example_id="live-calculator-zero-latency",
        prompt="Compute 1+1.",
        target_display="2",
        source_descriptors=(
            {
                "name": "calculator",
                "description": "evaluate a deterministic numeric expression",
                "arguments": ({"name": "expression", "kind": "string", "required": True},),
            },
        ),
        metadata={"benchmark_live_tools": ["calculator"]},
    )
    registry = build_replay_registry(example)
    registry.advance_runtime_step(0)
    observation = await registry.get("calculator").read({"expression": "1+1"})
    assert registry.next_runtime_step() is None
    assert observation.value == "2"


async def test_live_calculator_source_executes_deterministically() -> None:
    registry = build_replay_registry(_live_math_example())
    calculator = registry.get("calculator")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(calculator.read({"expression": "round((17**2+23)/6,2)"}))
    await asyncio.sleep(0)
    assert registry.next_runtime_step() == 1
    registry.advance_runtime_step(1)
    observation = await task
    assert observation.value == "52.00"
    assert observation.provenance == "deterministic-calculator"


async def test_live_calculator_source_rejects_unsafe_expression() -> None:
    registry = build_replay_registry(_live_math_example())
    calculator = registry.get("calculator")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(calculator.read({"expression": "__import__('os').getcwd()"}))
    await asyncio.sleep(0)
    registry.advance_runtime_step(1)
    observation = await task
    assert isinstance(observation.value, dict)
    assert "error" in observation.value


async def test_live_symbolic_source_rejects_non_scalar_expression_without_crashing() -> None:
    registry = build_replay_registry(_live_math_example())
    symbolic = registry.get("symbolic_math")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(
        symbolic.read(
            {
                "operation": "simplify",
                "expression": "x,1",
                "variables": "x",
            }
        )
    )
    await asyncio.sleep(0)
    registry.advance_runtime_step(1)
    observation = await task
    assert observation.value == {
        "operation": "simplify",
        "expression": "x,1",
        "variables": "x",
        "error": "symbolic expression must evaluate to a scalar expression",
    }
    assert observation.provenance == "deterministic-symbolic-math"


async def test_live_symbolic_source_rejects_incomplete_expression_without_crashing() -> None:
    registry = build_replay_registry(_live_math_example())
    symbolic = registry.get("symbolic_math")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(
        symbolic.read(
            {"operation": "simplify", "expression": "(x+1", "variables": "x"}
        )
    )
    await asyncio.sleep(0)
    registry.advance_runtime_step(1)
    observation = await task
    assert isinstance(observation.value, dict)
    assert observation.value["expression"] == "(x+1"
    assert "error" in observation.value
    assert observation.provenance == "deterministic-symbolic-math"


async def test_live_symbolic_source_solves_training_style_equation() -> None:
    registry = build_replay_registry(_live_math_example())
    symbolic = registry.get("symbolic_math")
    registry.advance_runtime_step(0)
    task = asyncio.create_task(
        symbolic.read(
            {
                "operation": "solve",
                "expression": "5*(6*x+(-19))-15*(6*x+(-70))=7375",
                "variables": "x",
            }
        )
    )
    await asyncio.sleep(0)
    registry.advance_runtime_step(1)
    observation = await task
    assert observation.value == "-107"
    assert observation.provenance == "deterministic-symbolic-math"

async def test_snapshot_mode_read_is_idempotent_and_never_sees_future_events():
    from cid.runtime.sources import RuntimeSnapshotSource, VersionAwareSource

    example = TrajectoryExample(
        example_id="snapshot-replay", prompt="Counter", target_display="2",
        source_descriptors=({"name": "counter", "description": "counter",
                             "dynamic": True, "versioned": True, "cacheable": False},),
        events=(ExternalEvent("counter", 1, 2, version="v1"),
                ExternalEvent("counter", 2, 4, version="v2")),
    )
    old = build_replay_registry(example).get("counter")
    new = build_replay_registry(example, replay_source_mode="snapshot").get("counter")
    assert isinstance(new, VersionAwareSource) and isinstance(new, RuntimeSnapshotSource)
    assert not isinstance(old, VersionAwareSource)
    for source in (old, new):
        source.on_runtime_step(1)
        pending = asyncio.create_task(source.read({}))
        await asyncio.sleep(0)
        assert not pending.done()
        source.on_runtime_step(2)
        first = await asyncio.wait_for(pending, 1)
        assert first.value == 1 and first.version == "v1"
    old_next = asyncio.create_task(old.read({}))
    await asyncio.sleep(0)
    assert not old_next.done()
    assert (await new.read({})).value == 1 and await new.version({}) == "v1"
    new.on_runtime_step(4)
    old.on_runtime_step(4)
    assert (await old_next).value == 2
    assert await new.version({}) == "v2"
    assert new.next_runtime_step() is None and old.next_runtime_step() is None
    for _ in range(3):
        assert (await asyncio.wait_for(new.read({}), 1)).value == 2
    blocked = asyncio.create_task(old.read({}))
    missing = asyncio.create_task(new.read({"other": 1}))
    await asyncio.sleep(0)
    assert not blocked.done() and not missing.done()
    for task in (blocked, missing):
        task.cancel()
    await asyncio.gather(blocked, missing, return_exceptions=True)


async def test_snapshot_mode_keeps_stream_consumption():
    from cid.runtime.sources import VersionAwareSource

    example = TrajectoryExample(
        example_id="stream", prompt="Counter", target_display="2",
        source_descriptors=({"name": "counter", "description": "counter",
                             "dynamic": True, "versioned": True, "streamable": True},),
        events=(ExternalEvent("counter", 1, 2, version="v1"),
                ExternalEvent("counter", 2, 4, version="v2")),
    )
    source = build_replay_registry(example, replay_source_mode="snapshot").get("counter")
    assert not isinstance(source, VersionAwareSource)
    source.on_runtime_step(2)
    assert (await source.read({})).value == 1
    again = asyncio.create_task(source.read({}))
    await asyncio.sleep(0)
    assert not again.done()
    source.on_runtime_step(4)
    assert (await asyncio.wait_for(again, 1)).value == 2


async def test_snapshot_version_contract_is_explicit_not_future_conditioned():
    import pytest

    from cid.runtime.sources import VersionAwareSource

    for future_version, future_value, valid in [
        ("v2", {"n": 2}, True), ("v1", {"n": 1}, True),
        (None, {"n": 2}, False), ("v1", {"n": 2}, False),
        ("", {"n": 2}, False), (3, {"n": 2}, False),
    ]:
        example = TrajectoryExample(
            example_id="version-contract", prompt="Counter", target_display="2",
            source_descriptors=({"name": "counter", "description": "counter",
                                 "dynamic": True, "versioned": True},),
            events=(ExternalEvent("counter", {"n": 1}, 2, version="v1"),
                    ExternalEvent("counter", future_value, 4, version=future_version)),
        )
        # The historical registry remains usable even for an incompatible snapshot schedule.
        build_replay_registry(example)
        if not valid:
            with pytest.raises(ValueError, match="snapshot replay"):
                build_replay_registry(example, replay_source_mode="snapshot")
            continue
        source = build_replay_registry(example, replay_source_mode="snapshot").get("counter")
        assert isinstance(source, VersionAwareSource)
        # The schedule and returned snapshots must remain independent from mutable callers.
        example.events[0].value["n"] = 888
        source.on_runtime_step(2)
        observed = await source.read({})
        assert observed.value == {"n": 1} and await source.version({}) == "v1"
        observed.value["n"] = 999
        assert (await source.read({})).value == {"n": 1}
        source.on_runtime_step(4)
        assert await source.version({}) == future_version
        assert (await source.read({})).value == future_value


async def test_snapshot_mode_runs_version_checks_and_preserves_both_receipts():
    example = TrajectoryExample(
        example_id="replay-dynamic-snapshot", prompt="Return the latest counter value.",
        target_display="2",
        source_descriptors=({"name": "counter", "description": "versioned counter",
                             "arguments": ({"name": "key", "required": True},),
                             "cacheable": False, "dynamic": True, "versioned": True},),
        events=(ExternalEvent("counter", 1, 2, version="v1", arguments={"key": "value"}),
                ExternalEvent("counter", 2, 4, version="v2", arguments={"key": "value"})),
    )
    field, cell_id = CognitiveField.empty(capacity=2, width=4).allocate()
    result = await run_replay_case(
        ReplayPolicy(cell_id), example, thought=field,
        display=DisplayCanvas.masked(length=1, mask_token_id=-1),
        expected_display_ids=(2,), runtime_config=RuntimeConfig(max_steps=12),
        replay_source_mode="snapshot",
    )
    trace = result.runtime.trace.events
    receipts = [e for e in trace if e.kind == "binding_observation_updated"]
    assert [e.payload["version"] for e in receipts] == ["v1", "v2"]
    assert [e.payload["runtime_step"] for e in receipts][0] >= 2
    assert [e.payload["runtime_step"] for e in receipts][1] >= 4
    assert any(e.kind == "version_check_finished" for e in trace)
    assert result.evaluation.converged and result.evaluation.exact_display


async def test_snapshot_flag_does_not_change_static_or_unversioned_sources():
    for dynamic, versioned in [(False, False), (False, True), (True, False)]:
        example = TrajectoryExample(
            example_id="unchanged-source", prompt="value", target_display="1",
            source_descriptors=({"name": "counter", "description": "counter",
                                 "dynamic": dynamic, "versioned": versioned},),
            events=(ExternalEvent("counter", 1, 0, version="v1"),),
        )
        old = build_replay_registry(example).get("counter")
        opt = build_replay_registry(example, replay_source_mode="snapshot").get("counter")
        assert type(opt) is type(old)
        opt.on_runtime_step(0)
        assert (await opt.read({})).value == 1
        task = asyncio.create_task(opt.read({}))
        await asyncio.sleep(0)
        assert not task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_snapshot_reused_version_validates_json_types_not_python_equality():
    import pytest

    def fixture(future):
        return TrajectoryExample(
            example_id="typed-json", prompt="value", target_display="true",
            source_descriptors=({"name": "counter", "description": "counter",
                                 "dynamic": True, "versioned": True},),
            events=(ExternalEvent("counter", {"a": [True], "b": 2}, 2, version="1"),
                    ExternalEvent("counter", future, 4, version="1")),
        )

    build_replay_registry(fixture({"b": 2, "a": [True]}), replay_source_mode="snapshot")
    conflict = fixture({"a": [1], "b": 2})
    build_replay_registry(conflict)
    with pytest.raises(ValueError, match="reused for different values"):
        build_replay_registry(conflict, replay_source_mode="snapshot")
