# Opt-in native early auxiliary prefix

This is a training schedule diagnostic, not an inference or acceptance change.
After independently verified native revision and optional Need/control indices have
been configured, use `train-full --native-aux-prefix-replay-transitions-per-aux 2`
to enable a deterministic early prefix interleave. The default zero preserves
the ordinary canonical epoch schedule and identity.

The explicit mode requires single-rank CUDA/CPU DCP LFM-native (not NPU), microbatch 1, modern data-order
v5, and same-world resume only. It reorders *existing* canonical windows exactly
once per epoch: round robin across all validated auxiliary modes, at least the
requested cumulative ordinary replay transitions per auxiliary exposure, selecting
whole ordinary semantic-task groups; canonical language windows are added to
approximate the original nominal weighted language fraction. The leftover windows
retain their original relative canonical order. No duplicated value targets, new
labels, or additional optimizer work are added; original on-policy windows and
the selected auxiliary objectives are unchanged.

An optional predeclared `--native-aux-prefix-expected-order-sha256` must match
the exact initial epoch order and is part of resume identity. The prefix plan and
per-epoch canonical-ordered window SHA, mode counts, nominal
mass, seed and cumulative transitions are logged and saved to
`native-aux-prefix-epoch-N.json`. Actual per-rank course counters remain the
source of truth for labels observed during training. Same-world resume recomputes
the order exactly before applying the saved local-window offset; the exact order digest and cursor must match the DCP
epoch-progress metadata even when resuming to a new output directory. An existing
order manifest must also match. Elastic/cross-world and shifted bucket cursors are
explicitly rejected because whole-group selection can change canonical per-bucket
order. Input/sidecar hashes, objective weights and schedule version/ratio, seed and shuffle setting are
bound to the training dataset/resume identity. Validation uses the original
fixed unmodified ordering and no auxiliary labels.

Do not interpret prefix mode counts, lower loss, or earlier exposure as improved
model quality. Keep the matched original held-out free inference, answer accuracy,
language and dynamic-state checks as the selection gate.
