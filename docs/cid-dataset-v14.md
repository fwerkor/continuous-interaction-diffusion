# CID-Dataset v1.4 — reproducible conditional Thought supervision

v1.4 preserves the v1.3 base, Display annotations, tool-backed counterfactuals
and v1.2 Language SFT. It adds the exact 3,000 paired conditional Thought
fixtures (6,000 variants) and 128 held-out pairs (256 variants) used by the
formal 0.4B run begun 2026-11-29. These synthetic pairs hold the Prompt fixed
and vary a supplied Thought result. They are not autonomous tool tasks:
only source step 0 is supervised, and bootstrap and self-rollout are forbidden.
The validation fixtures are never appended to training. Supervision contract
v4 is required (`e0d43ac` or later); see [v1.3](cid-dataset-v13.md).

## Materialize the exact training files

Download the base `release/training-trajectories.jsonl` and the complete
`components/display-v13/` and `components/thought-v14/` directories from
[CID-Dataset v1.4](https://huggingface.co/datasets/fwerkor/CID-Dataset/tree/v1.4).
Also download the unchanged `components/language-sft/language-sft-train.jsonl`.

```sh
python scripts/build_cid_dataset_v14.py \
  --base /path/to/CID-Dataset/release/training-trajectories.jsonl \
  --v13-dir /path/to/CID-Dataset/components/display-v13 \
  --v14-dir /path/to/CID-Dataset/components/thought-v14 \
  --output /path/to/train.jsonl \
  --validation-output /path/to/validation.jsonl
```

Use `--materialized-v13 /path/to/v13.jsonl` instead of `--base` and
`--v13-dir` when the v1.3 file has already been materialized. The script
checks both overlay identities, exact bytes, and record counts before replacing
outputs. Allow disk space for temporary materializations.

| File | Examples | SHA-256 |
|---|---:|---|
| Training trajectories | 434,230 | `20abac6ade3f90f4baad6d6113db927f6c206e169b9b4bbbf6e2837625a46379` |
| Validation trajectories | 1,024 | `550a17f19451dcf934151a94b8adb94cd07baf0260b1ca8f071dcf0cfb1cb24d` |
| Language SFT train | unchanged | `6fcb35260d95b4e252b8dbbef9284732a58da2660d8a35df611e670adb62a4e8` |

The full validation snapshot contains the original 512 held-out trajectories,
256 independent tool counterfactuals and 256 independent conditional Thought
variants, in the original order. The last component tests supplied Thought
control only, and is excluded from autonomous runtime validation. The default
Hugging Face loader still exposes the original base; materialization is
required to apply overlays. Language SFT remains separate, mixed at 20% of
reference tokens without Thought/tool supervision.

The formal run began with training revision `e0d43ac`; it resumed with
`ea6cece` (performance-only trajectory caching and batched scalar supervision).
The materialized data and validation files identify the run's exact inputs;
this is not a claim of bitwise optimizer reproducibility across hardware.
