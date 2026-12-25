#!/usr/bin/env bash
# Fresh joint CID training. The caller selects visible GPUs and the Python environment.
set -euo pipefail
: "${MODEL:?set MODEL to the pretrained LFM2.5 diffusion checkpoint}"
: "${TRAIN_DATA:?set TRAIN_DATA to train-v14.jsonl}"
: "${VAL_DATA:?set VAL_DATA to validation-v14.jsonl}"
: "${LANGUAGE_DATA:?set LANGUAGE_DATA to language-sft-train.jsonl}"
: "${OUT:?set OUT to a new checkpoint directory}"
export PYTHONPATH="$(cd "$(dirname "$0")"/../src && pwd):${PYTHONPATH:-}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node="${GPUS:-3}" \
  -m cid.cli train-full --model "$MODEL" --device cuda --dtype bf16 \
  --interaction-architecture joint --backbone-protocol lfm-native \
  --data "$TRAIN_DATA" --validation-data "$VAL_DATA" --output-dir "$OUT" \
  --language-sft-data "$LANGUAGE_DATA" --language-sft-token-fraction .20 \
  --language-sft-max-prompt-tokens 1024 --semantic-pooling order-aware-v2 \
  --thought-capacity 128 --thought-tokens 32 --max-display-tokens 1536 --display-canvas-tokens 64 \
  --display-canvas-slack-max "${DISPLAY_CANVAS_SLACK_MAX:-1}" \
  --epochs 3 --teacher-forcing-epochs 1 --rollout-ramp-epochs 2 --rollout-horizon 3 \
  --rollout-display-repetition-score-multiplier .7 \
  --micro-batch-size 3 --target-global-batch-size 36 --gradient-checkpointing \
  --fsdp-no-sync-accumulation --learning-rate 1e-4 --backbone-lr-scale .03 \
  --embedding-lr-scale .005 --weight-decay .01 --lr-schedule wsd-linear \
  --warmup-ratio .01 --wsd-decay-ratio .10 --min-learning-rate-ratio .10 \
  --max-grad-norm 1 --seed 0 --log-every-steps 5 --checkpoint-every-steps 300 "$@"
