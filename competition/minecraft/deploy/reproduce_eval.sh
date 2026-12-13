#!/usr/bin/env bash
# Reproducible private evaluation wrapper for the strongest verified Minecraft result
# (Base BF16 vs sft-knowledge-v4 vs grpo-v4-step6).
#
# Usage:
#   # 1. Zero-GPU audit of committed controlled-eval + frozen 50-QA artifacts
#   #    (works on python3 >= 3.9; pass --python-bin python3.12 to match Halo's Python 3.12 runtime):
#   bash competition/minecraft/deploy/reproduce_eval.sh --verify-local --python-bin python3.12
#
#   # 2. Live Modal 4-task gameplay evaluation (48 eps: 4 tasks x 6 spawns x 2 repeats):
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite gameplay \
#     --model "unsloth/gpt-oss-20b-BF16" --run-name eval-base --out-dir /tmp/halo-mc-reproduce
#
#   # 3. Live Modal frozen paraphrase-audited 50-QA rubric evaluation:
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite qa50 \
#     --model "unsloth/gpt-oss-20b-BF16" --out-dir /tmp/halo-mc-reproduce
#
#   # 4. Both suites:
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite all \
#     --model "<public-hf-model-or-modal-vol-path>" --run-name eval-trained --out-dir /tmp/halo-mc-reproduce

set -euo pipefail

SUITE="verify-local"
MODEL="unsloth/gpt-oss-20b-BF16"
RUN_NAME="repro-eval"
OUT_DIR="/tmp/halo-mc-reproduce"
MODAL_BIN="${MODAL_BIN:-modal}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify-local) SUITE="verify-local"; shift ;;
    --suite) SUITE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --modal-bin) MODAL_BIN="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$SUITE" in
  verify-local|gameplay|qa50|all) ;;
  *)
    echo "Unknown --suite value: $SUITE (expected: verify-local, gameplay, qa50, or all)" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT_DIR"

if [[ "$SUITE" == "verify-local" ]]; then
  exec "$PYTHON_BIN" competition/minecraft/halo_env/verify_controlled_results.py
fi

if [[ "$SUITE" == "gameplay" || "$SUITE" == "all" ]]; then
  MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL_BIN" run competition/minecraft/deploy/modal_eval.py \
    --run "$RUN_NAME" \
    --serve "$MODEL" \
    --tasks wood_age,stone_age,smelting,iron_age \
    --seeds 6 \
    --repeats 2 \
    --shards 12 \
    --history-turns 0 \
    --keep-last-observations 3 \
    --out "$OUT_DIR"
fi

if [[ "$SUITE" == "qa50" || "$SUITE" == "all" ]]; then
  MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL_BIN" run competition/minecraft/deploy/modal_eval_qa_100.py \
    --benchmark competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json \
    --checkpoints "$MODEL" \
    --out "$OUT_DIR/${RUN_NAME}_qa50_results.json"
fi
