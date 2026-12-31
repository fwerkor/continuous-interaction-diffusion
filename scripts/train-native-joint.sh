#!/usr/bin/env bash
# Joint CID-v1-0.4B full-parameter training. The caller supplies local assets.
set -euo pipefail
: "${MODEL:?set MODEL to the pretrained LFM2.5 diffusion checkpoint}"
: "${TRAIN_DATA:?set TRAIN_DATA to train-v14.jsonl}"
: "${VAL_DATA:?set VAL_DATA to validation-v14.jsonl}"
: "${LANGUAGE_DATA:?set LANGUAGE_DATA to language-sft-train.jsonl}"
: "${OUT:?set OUT to a new checkpoint directory}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Load the current recipe, then any partial experiment overrides. Existing
# environment values take precedence in both files.
# shellcheck source=/dev/null
source "$ROOT/configs/cid-v1-0.4b-native-joint.sh"
if [[ -n ${CID_TRAINING_CONFIG:-} ]]; then
  # shellcheck source=/dev/null
  source "$CID_TRAINING_CONFIG"
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node="$GPUS" \
  -m cid.cli train-full --model "$MODEL" --device cuda --dtype bf16 \
  --interaction-architecture joint --backbone-protocol lfm-native \
  --data "$TRAIN_DATA" --validation-data "$VAL_DATA" --output-dir "$OUT" \
  --language-sft-data "$LANGUAGE_DATA" --language-sft-token-fraction "$LANGUAGE_SFT_TOKEN_FRACTION" \
  --language-sft-max-prompt-tokens "$LANGUAGE_SFT_MAX_PROMPT_TOKENS" --semantic-pooling order-aware-v2 \
  --thought-capacity 128 --thought-tokens 32 --max-display-tokens 1536 \
  --display-canvas-tokens "$DISPLAY_CANVAS_TOKENS" \
  --display-canvas-slack-max "$DISPLAY_CANVAS_SLACK_MAX" \
  --display-canvas-slack-limit "$DISPLAY_CANVAS_SLACK_LIMIT" \
  --epochs "$EPOCHS" --teacher-forcing-epochs "$TEACHER_FORCING_EPOCHS" \
  --rollout-ramp-epochs "$ROLLOUT_RAMP_EPOCHS" --rollout-horizon "$ROLLOUT_HORIZON" \
  --rollout-display-repetition-score-multiplier .7 \
  --micro-batch-size "$MICRO_BATCH_SIZE" --target-global-batch-size "$TARGET_GLOBAL_BATCH_SIZE" \
  --gradient-checkpointing --fsdp-no-sync-accumulation \
  --learning-rate "$LEARNING_RATE" --backbone-lr-scale "$BACKBONE_LR_SCALE" \
  --embedding-lr-scale "$EMBEDDING_LR_SCALE" --weight-decay "$WEIGHT_DECAY" \
  --lr-schedule wsd-linear --warmup-ratio "$WARMUP_RATIO" \
  --wsd-decay-ratio "$WSD_DECAY_RATIO" --min-learning-rate-ratio "$MIN_LEARNING_RATE_RATIO" \
  --max-grad-norm "$MAX_GRAD_NORM" --seed "$SEED" --log-every-steps "$LOG_EVERY_STEPS" \
  --checkpoint-every-steps "$CHECKPOINT_EVERY_STEPS" "$@"
