# Evaluation contract

CID evaluation separates model/output quality from interaction behavior. Runtime traces are the
source of truth for interaction timing; task datasets define expected external observations and,
when a tokenizer-specific harness is available, expected display tokens. Teacher-forced and detached
free-rollout metrics produced by the trainer are per-transition head diagnostics; they must not be
reported as end-to-end task success. Stage A therefore also runs a bounded set of held-out examples
through the actual runtime from an empty TCT and canonical unresolved Display after each epoch.

For public end-to-end benchmarks, see [CID public benchmark scoring](benchmark-scoring.md)
for the separate Task Accuracy and Answer Discovery Rate definitions and auditing
requirements. Answer discovery is not synonymous with a correct final answer.

## Per-runtime interaction metrics

`cid.metrics.summarize_runtime()` reports both step-level interaction behavior and wall-clock runtime
telemetry. The runtime records explicit tool start, ready, bind, model-step, and trajectory boundary
events so tool service time is separated from scheduler/drain delay. Reported fields include:

- **latent-to-executable steps**: for each `need_id`, the first executable step minus the first step
  where the latent need is visible to the runtime;
- **binding-to-observation steps** and **observation-to-projection steps**;
- external refresh, cognitive projection, cache-hit, and deduplicated-job counts;
- **runtime wall time** and cumulative model-compute time;
- **tool latency** for completed external reads, including the full per-call sample vector plus mean,
  P50, P95, and maximum;
- **tool wait time**: the union of intervals in which at least one external read is pending, and
  **tool wait ratio**: that duration divided by runtime wall time;
- **model-tool overlap** and **latency hidden ratio**: overlap duration divided by tool wait time;
- time-weighted mean and peak concurrent tool calls;
- **ready-to-bind delay**: wall-clock time from an external read becoming ready to its first binding
  observation update, reported as individual samples plus mean and P95;
- cognitive reclamation and compaction counts.

`tool_wait_overlap_s` is retained as a compatibility alias for `model_tool_overlap_s`. All wall-clock
ratios are computed from interval unions, so concurrent calls do not double-count elapsed time.
Open calls that are still pending when a trajectory ends contribute to tool wait and concurrency but
not to the completed-call latency distribution.

The three step latency metrics use CID model/runtime steps, not seconds. A zero value can therefore
mean same-step progress. Wall-clock metrics use `time.monotonic()` and are intended for comparing
actual execution behavior on a fixed evaluation setup.

### Raw trace persistence

Each neural benchmark JSONL row includes `trace_events`. Timestamps are seconds relative to the
trajectory's first trace event; process-global monotonic timestamps are not serialized. Each
`model_step_finished` events can also record the full and visible Display token IDs, unresolved-token
count, realized/active-span lengths, and tokenizer-decoded Display text. This richer instrumentation
is disabled by default for `cid benchmark` so latency/throughput measurements do not pay the
per-step Display snapshot cost; pass `--trace-display` when Display evolution is being analyzed.
Stage A epoch-end runtime validation enables Display tracing automatically and persists the same
trace events.

## Task-level freshness and display metrics

`cid.evaluation.evaluate_runtime_result()` combines a `RuntimeResult` with its
`TrajectoryExample`:

- **converged**: whether the runtime reached an accepted terminal state before its budget;
- **exact display**: exact token-ID equality when the benchmark harness supplies expected display
  IDs; the core evaluator deliberately does not own a tokenizer;
- **observation coverage**: observed expected work items divided by unique expected work items;
- **fresh observations**: observed work items matching the latest dataset event for the same
  `(source, canonical arguments)` key;
- **stale observations**: observed work items whose value or explicit version differs from that
  latest expected event;
- **missing observations**: expected work items for which no observation was available;
- **stale observation rate**: stale observations divided by observed work items.

If a trajectory contains multiple versions for the same source/argument work key, only the event
with the greatest `arrival_step` is treated as the final freshness target. This makes dynamic and
streaming tasks measure whether the model/runtime ends on the latest state; observing an earlier
valid value alone does not satisfy the freshness target.

`RuntimeEvaluationSummary` aggregates task results into convergence rate, exact-display accuracy,
global observation coverage/staleness, interaction delays, tool-call latency distributions,
wall-clock wait/overlap ratios, ready-to-bind delay, and concurrency. Ratio aggregation is weighted
by elapsed time across tasks. Exact-display accuracy is computed only
over tasks for which expected display token IDs were supplied.

## Deterministic dataset replay

`ScheduledReplaySource` and `run_replay_case()` provide a step-exact replay layer for
`TrajectoryExample.events`. Replay uses a logical runtime clock that is distinct from the count of
model forward passes, so an event with `arrival_step=4` becomes visible on logical runtime step 4
regardless of CPU/GPU speed. During quiescence the replay clock may advance to the next scheduled
event without consuming a model step. Dynamic sources return the newest not-yet-observed version
available at that logical step; later refreshes block until a new dataset version becomes visible.
No wall-clock sleep multiplier is used to approximate dataset time. Consequently, wall-clock tool
latencies from `ScheduledReplaySource` describe replay/runtime behavior and must not be presented as
network or live-tool latency. For live-tool efficiency measurements, the same trace and metric
contract should be used with actual source implementations.


For a separate deployment-realism diagnostic, use `benchmark --replay-source-mode snapshot`.
The default `scheduled-events` and historical acceptance protocol are unchanged. Only
non-streamable scheduled sources with explicit dynamic and versioned descriptors switch to
read-only current-value services. A read waits until the first observation for its exact argument key becomes due, then returns
the latest due value on **every** read (including after the last event). Snapshots always expose
the existing version probe interface. For this mode,
nonempty string version labels must be provided, and a version cannot identify different values
for one canonical argument key (compare canonical JSON, preserving value types).
Incompatible schedules raise a configuration error
instead of choosing a different protocol from future labels; duplicate observations
of the same value/version are legal. Unknown argument keys still have
no available observation and obey the runtime deadline. Streamable descriptors retain
the historical consuming-read behavior, as do static or unversioned descriptors; this flag
is not a realistic stream simulator.
A snapshot does not force delivery of a future event or make a premature answer correct.
Report this alternative protocol separately, including version checks, redundant reads,
receipt versions, correctness, and termination. Less wall-clock waiting can merely
reflect removal of synthetic blocking or over-refresh costs, not model improvement.
The mode is included in every benchmark record and its summary configuration.

The replay runner constructs source descriptors and protected facts from the trajectory, executes
the supplied `CIDPolicy`, then immediately evaluates the resulting runtime trace/final state with
the metric contract above. Model-specific initialization still belongs outside the core: a neural
benchmark harness chooses tokenizer-dependent display IDs, TCT width/capacity, checkpoints, and
dataset splits before calling `run_replay_case()`.

### Display repetition checks on recorded runs

Use the existing benchmark JSONL, not a reference-answer file:

```bash
python scripts/score_display_quality.py candidate.jsonl --baseline baseline.jsonl \
  --mask-id MASK_TOKEN_ID --eos-id EOS_TOKEN_ID --output display-quality.json
```

Supply the actual tokenizer IDs from each checkpoint (use the baseline-prefixed
flags when they differ). Token statistics use original Display IDs, stopping
at EOS and never forming n-grams across holes. Without a MASK ID, only
explicitly hole-free rows have known token counts. The micro-averaged n-gram
excess is the number of occurrences beyond the first **within each answer**,
divided by all observed 4-grams. Short outputs with no 4-grams have no rate.
Word statistics use case-folded Unicode word tokens; the character view
removes whitespace and reports whitespace share separately. Compare different
tokenizers primarily using the text-based views.

Always check empties, punctuation/symbol-only outputs, lengths, accepted task
metrics, unresolved cells, coverage and convergence alongside repetition. A
correct literal number or an intentional refrain can repeat. These are
diagnostics, not a replacement for grading task correctness, English meaning,
or evidence-driven revisions. Paired comparisons require identical example
IDs and report changes per case without embedding prompts or answers.

Matching example IDs alone does not establish a controlled comparison: also pin the
checkpoint (when testing decoding), tokenizer, seed, runtime settings, step and
time budgets, and device/dtype. Observation coverage inherits the benchmark
convention of 1.0 for no-tool cases; report required-tool coverage on its own
cohort when interpreting retrieval performance. MASK and EOS must be distinct.
