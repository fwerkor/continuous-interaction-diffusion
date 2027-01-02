from __future__ import annotations

import ast
import asyncio
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from tokenize import TokenError
from typing import Any

from cid.contracts import ArgumentDescriptor, CIDPolicy, Observation, SourceDescriptor
from cid.data import ExternalEvent, TrajectoryExample
from cid.metrics import InteractionMetrics, summarize_runtime
from cid.runtime.bindings import canonical_work_key
from cid.runtime.engine import CIDRuntime, RuntimeConfig, RuntimeResult
from cid.runtime.sources import SourceRegistry
from cid.state import CognitiveField, DisplayCanvas, FactItem


@dataclass(frozen=True, slots=True)
class RuntimeTaskEvaluation:
    example_id: str
    converged: bool
    exact_display: bool | None
    unresolved_display_tokens: int
    expected_observations: int
    observed_work_items: int
    fresh_observations: int
    stale_observations: int
    missing_observations: int
    observation_coverage: float
    stale_observation_rate: float
    interaction: InteractionMetrics


@dataclass(frozen=True, slots=True)
class RuntimeEvaluationSummary:
    tasks: int
    convergence_rate: float
    exact_display_tasks: int
    exact_display_accuracy: float
    observation_coverage: float
    stale_observation_rate: float
    mean_latent_to_executable_steps: float
    mean_binding_to_observation_steps: float
    mean_observation_to_projection_steps: float
    external_refreshes: int
    cache_hits: int
    deduplicated_jobs: int
    cognitive_projections: int
    total_runtime_wall_time_s: float
    mean_runtime_wall_time_s: float
    total_model_compute_s: float
    total_tool_wait_s: float
    tool_wait_ratio: float
    model_tool_overlap_s: float
    model_tool_overlap_ratio: float
    latency_hidden_ratio: float
    tool_calls_completed: int
    tool_latency_mean_s: float
    tool_latency_p50_s: float
    tool_latency_p95_s: float
    tool_latency_max_s: float
    mean_tool_concurrency: float
    peak_tool_concurrency: int
    mean_ready_to_bind_s: float
    ready_to_bind_p95_s: float


@dataclass(frozen=True, slots=True)
class ReplayEvaluationResult:
    runtime: RuntimeResult
    evaluation: RuntimeTaskEvaluation


_TERMINAL_DISPLAY_PUNCTUATION = frozenset(".!?。！？")


def normalize_display_for_exact_match(value: str) -> str:
    """Canonicalize harmless surface variation before answer-level exact matching."""

    normalized = unicodedata.normalize("NFKC", str(value))
    normalized = " ".join(normalized.split()).strip()
    while normalized and normalized[-1] in _TERMINAL_DISPLAY_PUNCTUATION:
        normalized = normalized[:-1].rstrip()
    return normalized


def display_exact_match(prediction: str, reference: str) -> bool:
    return normalize_display_for_exact_match(prediction) == normalize_display_for_exact_match(
        reference
    )


class _StepScheduledReplaySource:
    """Step-exact immutable event schedule shared by replay protocols."""

    def __init__(
        self,
        descriptor: SourceDescriptor,
        events: tuple[ExternalEvent, ...],
    ) -> None:
        self.descriptor = descriptor
        grouped: dict[str, list[ExternalEvent]] = defaultdict(list)
        for event in events:
            if event.source != descriptor.name:
                raise ValueError("replay source event name does not match its descriptor")
            grouped[canonical_work_key(event.source, event.arguments)].append(event)
        self._events = {
            work_key: tuple(sorted(items, key=lambda item: item.arrival_step))
            for work_key, items in grouped.items()
        }
        self._last_index: dict[str, int] = {}
        self._step = -1
        self._wake = asyncio.Event()

    def on_runtime_step(self, step: int) -> None:
        if step < self._step:
            raise ValueError("replay source runtime step cannot move backwards")
        self._step = step
        wake = self._wake
        self._wake = asyncio.Event()
        wake.set()

    def next_runtime_step(self) -> int | None:
        candidates = tuple(
            event.arrival_step
            for events in self._events.values()
            for event in events
            if event.arrival_step > self._step
        )
        return min(candidates) if candidates else None

class ScheduledReplaySource(_StepScheduledReplaySource):
    """Historical event-consuming replay; later reads wait for a new event."""

    def current_runtime_version(self, arguments: Mapping[str, Any]) -> str | None:
        work_key = canonical_work_key(self.descriptor.name, arguments)
        due = tuple(
            event for event in self._events.get(work_key, ()) if event.arrival_step <= self._step
        )
        return due[-1].version if due else None

    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        work_key = canonical_work_key(self.descriptor.name, arguments)
        events = self._events.get(work_key, ())
        while True:
            last_index = self._last_index.get(work_key, -1)
            due = tuple(
                (index, event)
                for index, event in enumerate(events)
                if index > last_index and event.arrival_step <= self._step
            )
            if due:
                index, event = due[-1]
                self._last_index[work_key] = index
                return Observation(
                    value=event.value,
                    version=event.version,
                    provenance=event.provenance or f"replay:{self.descriptor.name}",
                    observed_at=time.monotonic(),
                )
            wake = self._wake
            await wake.wait()


class SnapshotReplaySource(_StepScheduledReplaySource):
    """Opt-in simulation of a current-value service, not an event cursor."""

    def __init__(self, descriptor: SourceDescriptor, events: tuple[ExternalEvent, ...]) -> None:
        super().__init__(descriptor, deepcopy(events))

    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        work_key = canonical_work_key(self.descriptor.name, arguments)
        events = self._events.get(work_key, ())
        while True:
            due = [event for event in events if event.arrival_step <= self._step]
            if due:
                event = due[-1]
                return Observation(
                    value=deepcopy(event.value),
                    version=event.version,
                    provenance=event.provenance or f"replay:{self.descriptor.name}",
                    observed_at=time.monotonic(),
                )
            wake = self._wake
            await wake.wait()


class VersionedSnapshotReplaySource(SnapshotReplaySource):
    """Expose the same immediate version probe as VersionedMemorySource."""

    def current_runtime_version(self, arguments: Mapping[str, Any]) -> str | None:
        work_key = canonical_work_key(self.descriptor.name, arguments)
        due = [
            event for event in self._events.get(work_key, ()) if event.arrival_step <= self._step
        ]
        return due[-1].version if due else None

    async def version(self, arguments: Mapping[str, Any]) -> str | None:
        return self.current_runtime_version(arguments)


def _scheduled_replay_source(
    descriptor: SourceDescriptor, events: tuple[ExternalEvent, ...], mode: str
) -> _StepScheduledReplaySource:
    if (mode == "scheduled-events" or descriptor.streamable
            or not descriptor.dynamic or not descriptor.versioned):
        return ScheduledReplaySource(descriptor, events)
    # The protocol capability is declared, never inferred differently from a
    # trajectory's future labels. Reject incompatible datasets as configuration
    # errors rather than varying pre-arrival behavior for otherwise equal prefixes.
    versions_by_key: dict[str, dict[str, str]] = defaultdict(dict)
    for event in events:
        versions = versions_by_key[canonical_work_key(event.source, event.arguments)]
        if not isinstance(event.version, str) or not event.version.strip():
            raise ValueError("snapshot replay requires nonempty string version labels")
        # Canonical JSON retains types (unlike Python True == 1) and ignores key order.
        encoded_value = json.dumps(event.value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False)
        if event.version in versions and versions[event.version] != encoded_value:
            raise ValueError("snapshot replay version reused for different values")
        versions[event.version] = encoded_value
    return VersionedSnapshotReplaySource(descriptor, events)


_WORKSPACE_TOKEN = re.compile(r"[\w]+", re.UNICODE)


def _workspace_documents(example: TrajectoryExample) -> tuple[dict[str, Any], ...]:
    raw_documents = example.metadata.get("benchmark_workspace_documents", ())
    documents: list[dict[str, Any]] = []
    for item in raw_documents:
        if not isinstance(item, Mapping):
            continue
        resource_id = str(item.get("resource_id", "")).strip()
        title = str(item.get("title", "")).strip()
        if not resource_id or not title:
            continue
        documents.append(
            {
                "resource_id": resource_id,
                "title": title,
                "sentences": [str(value) for value in item.get("sentences", ())],
            }
        )
    return tuple(documents)


def _search_tokens(value: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return tuple(_WORKSPACE_TOKEN.findall(normalized))


def _rank_workspace_documents(
    query: str,
    documents: tuple[dict[str, Any], ...],
    *,
    top_k: int,
) -> tuple[dict[str, str], ...]:
    query_tokens = Counter(_search_tokens(query))
    document_tokens = []
    document_frequency: Counter[str] = Counter()
    for document in documents:
        title_tokens = Counter(_search_tokens(str(document["title"])))
        body_tokens = Counter(
            token
            for sentence in document["sentences"]
            for token in _search_tokens(str(sentence))
        )
        document_tokens.append((title_tokens, body_tokens))
        document_frequency.update(set(title_tokens) | set(body_tokens))

    total_documents = max(1, len(documents))
    normalized_query = " ".join(_search_tokens(query))
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for index, (document, (title_tokens, body_tokens)) in enumerate(
        zip(documents, document_tokens, strict=True)
    ):
        score = 0.0
        for token, query_count in query_tokens.items():
            idf = math.log((total_documents + 1) / (document_frequency[token] + 1)) + 1.0
            title_weight = 4.0 if title_tokens[token] else 0.0
            body_weight = min(float(body_tokens[token]), 2.0)
            score += idf * query_count * (title_weight + body_weight)
        normalized_title = " ".join(_search_tokens(str(document["title"])))
        if normalized_query and normalized_title and normalized_title in normalized_query:
            score += 6.0
        scored.append((score, -index, document))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    limit = max(1, min(int(top_k), len(scored))) if scored else 0
    return tuple(
        {"resource_id": str(item[2]["resource_id"]), "title": str(item[2]["title"])}
        for item in scored[:limit]
    )


class _StepDelayedSource:
    def __init__(self, descriptor: SourceDescriptor, *, latency_steps: int = 0) -> None:
        self.descriptor = descriptor
        self._latency_steps = max(0, int(latency_steps))
        self._step = 0
        self._pending: list[tuple[int, asyncio.Event]] = []

    def on_runtime_step(self, step: int) -> None:
        if step < self._step:
            raise ValueError("workspace source runtime step cannot move backwards")
        self._step = step
        remaining: list[tuple[int, asyncio.Event]] = []
        for due_step, event in self._pending:
            if due_step <= step:
                event.set()
            else:
                remaining.append((due_step, event))
        self._pending = remaining

    def next_runtime_step(self) -> int | None:
        future = [due_step for due_step, _ in self._pending if due_step > self._step]
        return min(future) if future else None

    async def _wait_for_latency(self) -> None:
        if self._latency_steps == 0:
            await asyncio.sleep(0)
            return
        event = asyncio.Event()
        due_step = self._step + self._latency_steps
        self._pending.append((due_step, event))
        await event.wait()


class TaskLocalWorkspaceSearchSource(_StepDelayedSource):
    def __init__(
        self,
        descriptor: SourceDescriptor,
        documents: tuple[dict[str, Any], ...],
        *,
        top_k: int = 5,
        wrap_query: bool = False,
        latency_steps: int = 0,
    ) -> None:
        super().__init__(descriptor, latency_steps=latency_steps)
        self._documents = documents
        self._top_k = top_k
        self._wrap_query = wrap_query

    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        query = str(arguments.get("query", "")).strip()
        await self._wait_for_latency()
        candidates = list(
            await asyncio.to_thread(
                _rank_workspace_documents,
                query,
                self._documents,
                top_k=self._top_k,
            )
        )
        value: Any = (
            {"query": query, "candidates": candidates}
            if self._wrap_query
            else candidates
        )
        return Observation(
            value=value,
            version="workspace-search-v1",
            provenance="task-local-workspace-search",
            observed_at=time.monotonic(),
        )


class TaskLocalWorkspaceReadSource(_StepDelayedSource):
    def __init__(
        self,
        descriptor: SourceDescriptor,
        documents: tuple[dict[str, Any], ...],
        *,
        latency_steps: int = 0,
    ) -> None:
        super().__init__(descriptor, latency_steps=latency_steps)
        self._documents = {str(item["resource_id"]): item for item in documents}

    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        resource_id = str(arguments.get("resource_id", "")).strip()
        await self._wait_for_latency()
        document = self._documents.get(resource_id)
        if document is None:
            value: Any = {"resource_id": resource_id, "error": "resource_not_found"}
        else:
            value = {
                "resource_id": resource_id,
                "title": str(document["title"]),
                "sentences": list(document["sentences"]),
            }
        return Observation(
            value=value,
            version=f"workspace-read-v1:{resource_id}",
            provenance=f"task-local-workspace-read:{resource_id}",
            observed_at=time.monotonic(),
        )


_CALCULATOR_FUNCTIONS = frozenset({"abs", "floor", "sqrt", "log", "round"})
_MAX_CALCULATOR_ABS = 1e100


def _checked_numeric(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("calculator expression must evaluate to a real number")
    if not math.isfinite(float(value)) or abs(float(value)) > _MAX_CALCULATOR_ABS:
        raise ValueError("calculator result is outside the supported range")
    return value


def _evaluate_calculator_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        return _checked_numeric(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_calculator_node(node.operand)
        return _checked_numeric(+value if isinstance(node.op, ast.UAdd) else -value)
    if isinstance(node, ast.BinOp):
        left = _evaluate_calculator_node(node.left)
        right = _evaluate_calculator_node(node.right)
        if isinstance(node.op, ast.Add):
            value = left + right
        elif isinstance(node.op, ast.Sub):
            value = left - right
        elif isinstance(node.op, ast.Mult):
            value = left * right
        elif isinstance(node.op, ast.Div):
            value = left / right
        elif isinstance(node.op, ast.FloorDiv):
            value = left // right
        elif isinstance(node.op, ast.Mod):
            value = left % right
        elif isinstance(node.op, ast.Pow):
            if abs(float(right)) > 12:
                raise ValueError("calculator exponent is outside the supported range")
            value = left**right
        else:
            raise ValueError("unsupported calculator operator")
        return _checked_numeric(value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in _CALCULATOR_FUNCTIONS or node.keywords:
            raise ValueError("unsupported calculator function")
        args = [_evaluate_calculator_node(item) for item in node.args]
        if name == "abs" and len(args) == 1:
            value = abs(args[0])
        elif name == "floor" and len(args) == 1:
            value = math.floor(args[0])
        elif name == "sqrt" and len(args) == 1:
            value = math.sqrt(args[0])
        elif name == "log" and len(args) in {1, 2}:
            value = math.log(*args)
        elif name == "round" and len(args) in {1, 2}:
            digits = int(args[1]) if len(args) == 2 else None
            if digits is not None and (args[1] != digits or not -12 <= digits <= 12):
                raise ValueError("round precision is outside the supported range")
            value = round(args[0], digits) if digits is not None else round(args[0])
        else:
            raise ValueError("invalid calculator function arguments")
        return _checked_numeric(value)
    raise ValueError("unsupported calculator expression")


def _evaluate_calculator(expression: str) -> str:
    expression = expression.strip()
    if not expression or len(expression) > 512:
        raise ValueError("calculator expression is empty or too long")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("calculator expression is too complex")
    value = _evaluate_calculator_node(tree.body)
    if (
        isinstance(tree.body, ast.Call)
        and isinstance(tree.body.func, ast.Name)
        and tree.body.func.id == "round"
        and len(tree.body.args) == 2
    ):
        digits_node = tree.body.args[1]
        if isinstance(digits_node, ast.Constant) and isinstance(digits_node.value, int):
            return f"{float(value):.{digits_node.value}f}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class DeterministicCalculatorSource(_StepDelayedSource):
    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        expression = str(arguments.get("expression", "")).strip()
        await self._wait_for_latency()
        try:
            value: Any = await asyncio.to_thread(_evaluate_calculator, expression)
        except (ArithmeticError, SyntaxError, ValueError, OverflowError) as exc:
            value = {"expression": expression, "error": str(exc)}
        return Observation(
            value=value,
            version=f"calculator-v1:{expression}",
            provenance="deterministic-calculator",
            observed_at=time.monotonic(),
        )


def _bounded_python_range(*args: int) -> range:
    values = range(*args)
    if len(values) > 100_000:
        raise ValueError("python range is too large")
    return values


_PYTHON_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "len": len,
    "max": max,
    "min": min,
    "range": _bounded_python_range,
    "round": round,
    "sorted": sorted,
    "sum": sum,
}
_PYTHON_ALLOWED_NODES = (
    ast.Expression,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Subscript,
    ast.Slice,
    ast.GeneratorExp,
    ast.ListComp,
    ast.comprehension,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitXor,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


def _evaluate_python_computation(code: str) -> str:
    code = code.strip()
    if not code or len(code) > 768:
        raise ValueError("python computation is empty or too long")
    tree = ast.parse(code, mode="eval")
    nodes = tuple(ast.walk(tree))
    if len(nodes) > 256:
        raise ValueError("python computation is too complex")
    comprehension_names = {
        target.id
        for node in nodes
        if isinstance(node, ast.comprehension)
        for target in (node.target,)
        if isinstance(target, ast.Name)
    }
    for node in nodes:
        if not isinstance(node, _PYTHON_ALLOWED_NODES):
            raise ValueError(f"unsupported python expression node: {type(node).__name__}")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int | float):
                raise ValueError("python computation supports numeric literals only")
            if abs(float(node.value)) > 1e12:
                raise ValueError("python numeric literal is outside the supported range")
        allowed_names = set(_PYTHON_FUNCTIONS) | comprehension_names
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise ValueError("python computation contains an undeclared name")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _PYTHON_FUNCTIONS
            or node.keywords
        ):
            raise ValueError("unsupported python function call")
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and abs(float(node.right.value)) > 12
        ):
            raise ValueError("python exponent is outside the supported range")
    value = eval(  # noqa: S307 - AST and callable whitelists define this expression sandbox.
        compile(tree, "<cid-benchmark-python>", "eval"),
        {"__builtins__": {}, **_PYTHON_FUNCTIONS},
        {},
    )
    if isinstance(value, bool) or not isinstance(value, int | float | list | tuple):
        raise ValueError("python computation returned an unsupported value type")
    if isinstance(value, (list, tuple)) and len(value) > 256:
        raise ValueError("python computation returned too many values")
    if (
        isinstance(tree.body, ast.Call)
        and isinstance(tree.body.func, ast.Name)
        and tree.body.func.id == "round"
        and len(tree.body.args) == 2
        and isinstance(tree.body.args[1], ast.Constant)
        and isinstance(tree.body.args[1].value, int)
    ):
        digits = tree.body.args[1].value
        if -12 <= digits <= 12:
            return f"{float(value):.{digits}f}"
    return str(value)


class DeterministicPythonSource(_StepDelayedSource):
    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        code = str(arguments.get("code", "")).strip()
        await self._wait_for_latency()
        try:
            value: Any = await asyncio.to_thread(_evaluate_python_computation, code)
        except (ArithmeticError, SyntaxError, TypeError, ValueError, OverflowError) as exc:
            value = {"code": code, "error": str(exc)}
        return Observation(
            value=value,
            version=f"python-v1:{code}",
            provenance="deterministic-python",
            observed_at=time.monotonic(),
        )


_SYMBOLIC_OPERATIONS = frozenset(
    {
        "solve",
        "solve_system",
        "expand",
        "factor",
        "simplify",
        "differentiate",
        "integrate",
        "equivalent",
    }
)
_SYMBOLIC_SAFE_TEXT = re.compile(r"^[0-9A-Za-z+\-*/^().,;= ]+$")


def _symbolic_variables(raw: str) -> tuple[str, ...]:
    variables = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not variables or len(variables) > 4:
        raise ValueError("symbolic variables must contain between one and four names")
    if any(not re.fullmatch(r"[A-Za-z]", item) for item in variables):
        raise ValueError("symbolic variables must be single ASCII letters")
    if len(set(variables)) != len(variables):
        raise ValueError("symbolic variables must be unique")
    return variables


def _parse_symbolic_expression(expression: str, symbols: Mapping[str, Any]) -> Any:
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr

    text = expression.strip().replace("^", "**")
    if not text or len(text) > 512 or not _SYMBOLIC_SAFE_TEXT.fullmatch(text):
        raise ValueError("symbolic expression contains unsupported text")
    identifiers = set(re.findall(r"[A-Za-z]+", text))
    if identifiers - set(symbols):
        raise ValueError("symbolic expression contains undeclared identifiers")
    global_dict = {
        "Integer": sp.Integer,
        "Rational": sp.Rational,
        "Float": sp.Float,
        "Symbol": sp.Symbol,
    }
    value = parse_expr(text, local_dict=dict(symbols), global_dict=global_dict, evaluate=True)
    if not isinstance(value, sp.Expr):
        raise ValueError("symbolic expression must evaluate to a scalar expression")
    if int(sp.count_ops(value)) > 100:
        raise ValueError("symbolic expression is too complex")
    for power in value.atoms(sp.Pow):
        exponent = power.exp
        if exponent.is_number and exponent.is_real and abs(float(exponent)) > 12:
            raise ValueError("symbolic exponent is outside the supported range")
    return value


def _symbolic_equation(text: str, symbols: Mapping[str, Any]) -> Any:
    import sympy as sp

    if "==" in text:
        left, right = text.split("==", 1)
    elif "=" in text:
        left, right = text.split("=", 1)
    else:
        return _parse_symbolic_expression(text, symbols)
    return sp.Eq(
        _parse_symbolic_expression(left, symbols),
        _parse_symbolic_expression(right, symbols),
    )


def _evaluate_symbolic(operation: str, expression: str, variables: str) -> str:
    import sympy as sp

    operation = operation.strip()
    if operation not in _SYMBOLIC_OPERATIONS:
        raise ValueError("unsupported symbolic operation")
    variable_names = _symbolic_variables(variables)
    symbols = {name: sp.Symbol(name) for name in variable_names}

    if operation == "solve":
        equation = _symbolic_equation(expression, symbols)
        variable = symbols[variable_names[0]]
        solutions = sp.solve(equation, variable)
        if len(solutions) > 16:
            raise ValueError("symbolic solve produced too many solutions")
        ordered = sorted(solutions, key=sp.default_sort_key)
        return ", ".join(sp.sstr(item) for item in ordered)

    if operation == "solve_system":
        equations = [
            _symbolic_equation(item.strip(), symbols)
            for item in expression.split(";")
            if item.strip()
        ]
        if not equations or len(equations) > 4:
            raise ValueError("symbolic system must contain between one and four equations")
        solutions = sp.solve(equations, tuple(symbols[name] for name in variable_names), dict=True)
        if len(solutions) != 1:
            return "; ".join(
                ", ".join(
                    f"{name}={sp.sstr(solution.get(symbols[name]))}"
                    for name in variable_names
                )
                for solution in solutions[:16]
            )
        solution = solutions[0]
        return ", ".join(
            f"{name}={sp.sstr(solution[symbols[name]])}" for name in variable_names
        )

    if operation == "integrate":
        match = re.fullmatch(r"integral\((.*),([A-Za-z]),([^,]+),([^,]+)\)", expression.strip())
        if match is None:
            raise ValueError("integrate expects integral(expression,variable,lower,upper)")
        body, variable_name, lower, upper = match.groups()
        if variable_name not in symbols:
            raise ValueError("integral variable must be declared")
        body_value = _parse_symbolic_expression(body, symbols)
        lower_value = _parse_symbolic_expression(lower, symbols)
        upper_value = _parse_symbolic_expression(upper, symbols)
        result = sp.integrate(
            body_value,
            (symbols[variable_name], lower_value, upper_value),
        )
        return sp.sstr(sp.factor(result))

    if operation == "equivalent":
        if "==" not in expression:
            raise ValueError("equivalent expects two expressions separated by ==")
        left, right = expression.split("==", 1)
        difference = sp.simplify(
            _parse_symbolic_expression(left, symbols)
            - _parse_symbolic_expression(right, symbols)
        )
        return "yes" if difference == 0 else "no"

    value = _parse_symbolic_expression(expression, symbols)
    if operation == "expand":
        result = sp.expand(value)
    elif operation == "factor":
        result = sp.factor(value)
    elif operation == "simplify":
        result = sp.cancel(value)
    elif operation == "differentiate":
        result = sp.diff(value, symbols[variable_names[0]])
    else:
        raise AssertionError(f"unhandled symbolic operation: {operation}")
    return sp.sstr(result)


class DeterministicSymbolicMathSource(_StepDelayedSource):
    async def read(self, arguments: Mapping[str, Any]) -> Observation:
        operation = str(arguments.get("operation", "")).strip()
        expression = str(arguments.get("expression", "")).strip()
        variables = str(arguments.get("variables", "")).strip()
        await self._wait_for_latency()
        try:
            value: Any = await asyncio.to_thread(
                _evaluate_symbolic, operation, expression, variables
            )
        except (
            ArithmeticError, SyntaxError, TokenError, TypeError, ValueError, OverflowError
        ) as exc:
            value = {
                "operation": operation,
                "expression": expression,
                "variables": variables,
                "error": str(exc),
            }
        return Observation(
            value=value,
            version=f"symbolic-math-v1:{operation}:{expression}:{variables}",
            provenance="deterministic-symbolic-math",
            observed_at=time.monotonic(),
        )


def build_replay_registry(
    example: TrajectoryExample, *, replay_source_mode: str = "scheduled-events"
) -> SourceRegistry:
    if replay_source_mode not in {"scheduled-events", "snapshot"}:
        raise ValueError("unknown replay source mode")
    registry = SourceRegistry()
    events_by_source: dict[str, list[ExternalEvent]] = defaultdict(list)
    for event in example.events:
        events_by_source[event.source].append(event)
    workspace_documents = _workspace_documents(example)
    workspace_top_k = int(example.metadata.get("benchmark_workspace_search_top_k", 5))
    workspace_latency_steps = int(
        example.metadata.get("benchmark_workspace_latency_steps", 0)
    )
    wrap_query = str(example.metadata.get("interaction_pattern", "")) == "decomposition_dag"
    live_tools = {str(name) for name in example.metadata.get("benchmark_live_tools", ())}
    live_tool_latency_steps = int(
        example.metadata.get("benchmark_live_tool_latency_steps", workspace_latency_steps)
    )
    for raw in example.source_descriptors:
        descriptor = _source_descriptor(raw)
        if descriptor.name in live_tools and descriptor.name == "calculator":
            source = DeterministicCalculatorSource(
                descriptor, latency_steps=live_tool_latency_steps
            )
        elif descriptor.name in live_tools and descriptor.name == "python":
            source = DeterministicPythonSource(descriptor, latency_steps=live_tool_latency_steps)
        elif descriptor.name in live_tools and descriptor.name == "symbolic_math":
            source = DeterministicSymbolicMathSource(
                descriptor, latency_steps=live_tool_latency_steps
            )
        elif workspace_documents and descriptor.name == "workspace_search":
            source = TaskLocalWorkspaceSearchSource(
                descriptor,
                workspace_documents,
                top_k=workspace_top_k,
                wrap_query=wrap_query,
                latency_steps=workspace_latency_steps,
            )
        elif workspace_documents and descriptor.name == "workspace_read":
            source = TaskLocalWorkspaceReadSource(
                descriptor,
                workspace_documents,
                latency_steps=workspace_latency_steps,
            )
        else:
            source = _scheduled_replay_source(
                descriptor,
                tuple(events_by_source.get(descriptor.name, ())),
                replay_source_mode,
            )
        registry.register(source)
    return registry


async def run_replay_case(
    policy: CIDPolicy,
    example: TrajectoryExample,
    *,
    thought: CognitiveField,
    display: DisplayCanvas,
    expected_display_ids: tuple[int, ...] | None = None,
    runtime_config: RuntimeConfig | None = None,
    replay_source_mode: str = "scheduled-events",
) -> ReplayEvaluationResult:
    max_event_step = max((event.arrival_step for event in example.events), default=0)
    config = runtime_config or RuntimeConfig(max_steps=max(16, max_event_step + 8))
    runtime = CIDRuntime(
        build_replay_registry(example, replay_source_mode=replay_source_mode), config
    )
    facts = tuple(
        FactItem(
            key=str(key),
            value=value,
            source_type="dataset",
            timestamp=0.0,
            provenance=example.example_id,
        )
        for key, value in example.protected_facts.items()
    )
    result = await runtime.run(
        policy,
        thought=thought,
        display=display,
        facts=facts,
        prompt=example.prompt,
    )
    return ReplayEvaluationResult(
        runtime=result,
        evaluation=evaluate_runtime_result(
            result,
            example,
            expected_display_ids=expected_display_ids,
        ),
    )


def summarize_evaluations(
    evaluations: tuple[RuntimeTaskEvaluation, ...],
) -> RuntimeEvaluationSummary:
    if not evaluations:
        raise ValueError("runtime evaluation summary requires at least one task")
    display_scored = tuple(item for item in evaluations if item.exact_display is not None)
    expected_observations = sum(item.expected_observations for item in evaluations)
    observed_work_items = sum(item.observed_work_items for item in evaluations)
    covered_observations = sum(
        item.expected_observations - item.missing_observations for item in evaluations
    )
    stale_observations = sum(item.stale_observations for item in evaluations)
    interactions = tuple(item.interaction for item in evaluations)
    total_runtime = sum(item.runtime_wall_time_s for item in interactions)
    total_tool_wait = sum(item.tool_wait_s for item in interactions)
    total_model_compute = sum(item.model_compute_s for item in interactions)
    total_overlap = sum(item.model_tool_overlap_s for item in interactions)
    tool_latencies = tuple(
        latency for item in interactions for latency in item.tool_latencies_s
    )
    ready_to_bind = tuple(
        delay for item in interactions for delay in item.ready_to_bind_delays_s
    )
    total_tool_service = sum(
        item.mean_tool_concurrency * item.runtime_wall_time_s for item in interactions
    )
    return RuntimeEvaluationSummary(
        tasks=len(evaluations),
        convergence_rate=_fraction(sum(item.converged for item in evaluations), len(evaluations)),
        exact_display_tasks=len(display_scored),
        exact_display_accuracy=(
            _fraction(
                sum(item.exact_display is True for item in display_scored),
                len(display_scored),
            )
            if display_scored
            else 0.0
        ),
        observation_coverage=(
            _fraction(covered_observations, expected_observations)
            if expected_observations
            else 1.0
        ),
        stale_observation_rate=(
            _fraction(stale_observations, observed_work_items) if observed_work_items else 0.0
        ),
        mean_latent_to_executable_steps=_mean_metric(
            evaluations, "mean_latent_to_executable_steps"
        ),
        mean_binding_to_observation_steps=_mean_metric(
            evaluations, "mean_binding_to_observation_steps"
        ),
        mean_observation_to_projection_steps=_mean_metric(
            evaluations, "mean_observation_to_projection_steps"
        ),
        external_refreshes=sum(item.external_refreshes for item in interactions),
        cache_hits=sum(item.cache_hits for item in interactions),
        deduplicated_jobs=sum(item.deduplicated_jobs for item in interactions),
        cognitive_projections=sum(item.cognitive_projections for item in interactions),
        total_runtime_wall_time_s=total_runtime,
        mean_runtime_wall_time_s=total_runtime / len(evaluations),
        total_model_compute_s=total_model_compute,
        total_tool_wait_s=total_tool_wait,
        tool_wait_ratio=_float_fraction(total_tool_wait, total_runtime),
        model_tool_overlap_s=total_overlap,
        model_tool_overlap_ratio=_float_fraction(total_overlap, total_runtime),
        latency_hidden_ratio=_float_fraction(total_overlap, total_tool_wait),
        tool_calls_completed=len(tool_latencies),
        tool_latency_mean_s=_mean_float(tool_latencies),
        tool_latency_p50_s=_percentile(tool_latencies, 0.50),
        tool_latency_p95_s=_percentile(tool_latencies, 0.95),
        tool_latency_max_s=max(tool_latencies, default=0.0),
        mean_tool_concurrency=_float_fraction(total_tool_service, total_runtime),
        peak_tool_concurrency=max(
            (item.peak_tool_concurrency for item in interactions), default=0
        ),
        mean_ready_to_bind_s=_mean_float(ready_to_bind),
        ready_to_bind_p95_s=_percentile(ready_to_bind, 0.95),
    )


def evaluate_runtime_result(
    result: RuntimeResult,
    example: TrajectoryExample,
    *,
    expected_display_ids: tuple[int, ...] | None = None,
) -> RuntimeTaskEvaluation:
    supporting_resource_ids = tuple(
        str(item)
        for item in example.metadata.get("benchmark_supporting_resource_ids", ())
        if str(item)
    )
    if supporting_resource_ids and _workspace_documents(example):
        expected_ids = set(supporting_resource_ids)
        observed_ids = {
            str(binding.observation.value.get("resource_id"))
            for binding in result.bindings
            if binding.source == "workspace_read"
            and binding.observation is not None
            and isinstance(binding.observation.value, Mapping)
            and binding.observation.value.get("error") is None
            and binding.observation.value.get("resource_id") is not None
        }
        fresh = len(expected_ids & observed_ids)
        stale = len(observed_ids - expected_ids)
        missing = len(expected_ids - observed_ids)
        expected_count = len(expected_ids)
        observed_count = len(observed_ids)
        observation_coverage = fresh / expected_count if expected_count else 1.0
    else:
        expected = _latest_expected_observations(example)
        observed = {
            binding.work_key: binding.observation
            for binding in result.bindings
            if binding.observation is not None
        }
        fresh = 0
        stale = 0
        missing = 0
        for work_key, event in expected.items():
            observation = observed.get(work_key)
            if observation is None:
                missing += 1
            elif _observation_matches(
                observation.value,
                observation.version,
                event.value,
                event.version,
            ):
                fresh += 1
            else:
                stale += 1
        expected_count = len(expected)
        observed_count = fresh + stale
        observation_coverage = observed_count / expected_count if expected_count else 1.0
    exact_display = (
        None
        if expected_display_ids is None
        else result.display.visible_token_ids == expected_display_ids
    )
    return RuntimeTaskEvaluation(
        example_id=example.example_id,
        converged=result.converged,
        exact_display=exact_display,
        unresolved_display_tokens=result.display.unresolved,
        expected_observations=expected_count,
        observed_work_items=observed_count,
        fresh_observations=fresh,
        stale_observations=stale,
        missing_observations=missing,
        observation_coverage=observation_coverage,
        stale_observation_rate=stale / observed_count if observed_count else 0.0,
        interaction=summarize_runtime(result),
    )


def _latest_expected_observations(example: TrajectoryExample) -> dict[str, Any]:
    latest: dict[str, Any] = {}
    for event in sorted(example.events, key=lambda item: item.arrival_step):
        latest[canonical_work_key(event.source, event.arguments)] = event
    return latest


def _observation_matches(
    observed_value: Any,
    observed_version: str | None,
    expected_value: Any,
    expected_version: str | None,
) -> bool:
    if expected_version is not None and observed_version != expected_version:
        return False
    return observed_value == expected_value


def _source_descriptor(raw: Mapping[str, Any]) -> SourceDescriptor:
    return SourceDescriptor(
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


def _fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _mean_metric(
    evaluations: tuple[RuntimeTaskEvaluation, ...],
    name: str,
) -> float:
    values = [float(getattr(item.interaction, name)) for item in evaluations]
    return sum(values) / len(values)


def _float_fraction(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _mean_float(values: tuple[float, ...]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: tuple[float, ...], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
