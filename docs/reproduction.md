# Reproducing the joint LFM training and release workflow

The implementation in `src/` is the single source of truth for training, inference, and
release conversion. Do not install an old source checkout into the training virtualenv:
an editable install takes precedence over a caller's `PYTHONPATH` only when the launcher's
paths are wrong. `scripts/train-native-joint.sh` always prepends its own `src/` directory.

## Joint Stage B training

Set `MODEL`, `TRAIN_DATA`, `VAL_DATA`, `LANGUAGE_DATA`, `OUT`, `GPUS`, and `PYTHON`, then run
`scripts/train-native-joint.sh`. It loads `configs/cid-v1-0.4b-native-joint.sh` by default:
three GPU ranks, three epochs, teacher-forcing epoch 1, rollout-ramp epoch 2, micro-batch 1,
target global batch 36, tight 64-token Display canvas, and checkpoints every 50 optimizer steps.
These values reproduce the current `run-b1` recipe; no machine-local source snapshot is required.
Environment variables override the defaults before the launcher is invoked. For the independent
source-complete teacher-stage course, use `EPOCHS=1`; it does not produce autonomous-rollout
evidence. `CID_TRAINING_CONFIG` may name an additional shell fragment for a partial override.
For new experiments, `DISPLAY_CANVAS_SLACK_MAX=8` enables surplus-canvas sampling. The sampled capacity is
bounded by `--display-canvas-slack-limit` (256 by default), so long-form answers are not
multiplied into oversized canvases. It never truncates a target and never shrinks an
autonomous rollout canvas. This covers short answers on larger preallocated canvases without switching
to the ordered-window initialization.

Resume with the same world size, micro-batch geometry, curriculum and optimizer semantics:
`scripts/train-native-joint.sh --resume CHECKPOINT`. Do not use the former micro-batch 3 or
300-step checkpoint interval as an implicit resume override; they are historical settings.
The trainer checkpoint carries the data order and both random-number streams, including the
canvas sampling stream. Updating the launcher does not hot-switch a running process: the existing
process keeps its loaded source and command-line configuration until a deliberate resume.

## Portable Hugging Face release

Freeze the selected FSDP checkpoint before the trainer rotates it. A hard-link copy on the
same filesystem is sufficient:

```bash
cp -al RUN/out/stage-b-step-XXXXXXXX SNAPSHOT
python scripts/export_stage_b_hf_release.py SNAPSHOT BASE_MODEL OUTPUT RELEASE_NAME
```

The exporter uses the same `CIDConfig`/`CIDModel` implementation as inference, checks every
weight key and shape, preserves tied `lm_head` storage, copies the tokenizer/license files,
and records the dataset and weight hashes in `cid_config.json`. It refuses to overwrite an
existing release directory. The Hugging Face token is not read or stored by this script;
authentication belongs to the uploading environment.

Load a portable release with `AutoModel.from_pretrained(..., trust_remote_code=True)`.
Calling raw `load_state_dict` on the saved file is not equivalent: the tied `lm_head` is
stored once, while the transformers loader reconstructs the tied parameter.

## Fixed-checkpoint evaluation

Evaluation must name an immutable checkpoint and an explicit inference commit. Changing the
checkpoint between tool and language evaluations invalidates their comparison. Record raw
JSONL results alongside the evaluation configuration. The tool and dialog probes used for
the 2026-12-25 canvas/convergence diagnosis are being incorporated as regression fixtures;
their outputs are diagnostic results, not public benchmark claims.

The 2026-12-25 step-78510 diagnosis found that a correct answer and EOS could remain stable
for many runtime steps while the convergence head stayed below threshold. Tight teacher
canvases were the measured confounder: across 48 fixed-checkpoint probes, tool convergence
was 22/24 at canvas 16 and 16/24 at canvas 64, while language 3-gram repeats rose from 0 to
51. This motivates surplus-canvas training; it is not evidence that an already trained model
is repaired by choosing a small inference canvas.

A subsequent teacher/autonomous terminal-state comparison showed an additional, independent
failure mode: identical correct answers can receive convergence probabilities near 1 on the
teacher state and near 0 on the model's own state. On the failed examples, autonomous Thought
semantics had cosine similarity 0.39 to the teacher and 4.3 times its norm, with malformed
self-written Thought tokens. The rollout-ramp epochs therefore remain essential; canvas
coverage alone is not a substitute for training on autonomous states.

For public scores use `scripts/prepare_public_benchmarks.py`,
`scripts/run_public_benchmark_sweep.py`, and `scripts/score_public_benchmark_results.py`.
Do not report a task metric unless language quality and runtime convergence are measured on
the same checkpoint.

## Experimental stability control

`--preserve-stable-semantics` is an opt-in diagnostic control. It retains the semantic vector
of a STABLE Thought cell only while no new percept is present and no explicit reopen targets
that cell. New evidence and revisions still update the cell. It is disabled by default and
must not be described as a general language-quality fix.

On one fixed 12-item held-out tool probe at step 78510, this control increased convergence
from 7/12 to 12/12 while preserving all 12 numeric answers. This is a small diagnostic result,
not a public benchmark claim.

## Language conditioning in joint training

Language SFT supplies Display-only supervision and must not create Thought targets. For both
identity-preserving and joint LFM-native paths, its input includes a deterministic request-only
Thought context. This keeps language replay aligned with occupied Thought states at inference
without supervising factual or tool trajectories. The joint regression test covers this contract.
