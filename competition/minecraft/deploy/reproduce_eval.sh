#!/usr/bin/env bash
# Reproducible private evaluation wrapper for Minecraft 1.21.4 + frozen 50-QA suites.
#
# Usage:
#   # 1. Zero-GPU audit of committed controlled-eval, frozen 50-QA, and final portal artifacts
#   #    (works on python3 >= 3.9; pass --python-bin python3.12 to match Halo's Python 3.12 runtime):
#   bash competition/minecraft/deploy/reproduce_eval.sh --verify-local --python-bin python3.12
#
#   # 2. Live Modal frozen final portal_frame_drill suite (all 12 keys: 3000000..3000005 x 2, temp=1.0,
#   #    provided kit {obsidian:12, cobblestone:16, flint_and_steel:1}; add --dry-run to print command only):
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite portal \
#     --model "unsloth/gpt-oss-20b-BF16" --run-name final-portal-base --out-dir /tmp/halo-mc-reproduce
#
#   # 3. Live Modal 4-task gameplay evaluation (48 eps: 4 tasks x 6 spawns x 2 repeats, temp=1.0):
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite gameplay \
#     --model "unsloth/gpt-oss-20b-BF16" --run-name eval-base --out-dir /tmp/halo-mc-reproduce
#
#   # 4. Live Modal frozen paraphrase-audited 50-QA rubric evaluation:
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite qa50 \
#     --model "unsloth/gpt-oss-20b-BF16" --out-dir /tmp/halo-mc-reproduce
#
#   # 5. All suites (portal + gameplay + qa50):
#   bash competition/minecraft/deploy/reproduce_eval.sh --suite all \
#     --model "<public-hf-model-or-modal-vol-path>" --run-name eval-trained --out-dir /tmp/halo-mc-reproduce

set -euo pipefail

SUITE="verify-local"
MODEL="unsloth/gpt-oss-20b-BF16"
RUN_NAME="repro-eval"
OUT_DIR="/tmp/halo-mc-reproduce"
TEMPERATURE="1.0"
PORTAL_SEEDS="3000000,3000001,3000002,3000003,3000004,3000005"
PORTAL_REPEATS="0,1"
MODAL_BIN="${MODAL_BIN:-modal}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify-local) SUITE="verify-local"; shift ;;
    --suite) SUITE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --portal-seeds) PORTAL_SEEDS="$2"; shift 2 ;;
    --portal-repeats) PORTAL_REPEATS="$2"; shift 2 ;;
    --modal-bin) MODAL_BIN="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$SUITE" in
  verify-local|portal|gameplay|qa50|all) ;;
  *)
    echo "Unknown --suite value: $SUITE (expected: verify-local, portal, gameplay, qa50, or all)" >&2
    exit 2
    ;;
esac

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

mkdir -p "$OUT_DIR"

if [[ "$SUITE" == "verify-local" ]]; then
  run_cmd "$PYTHON_BIN" competition/minecraft/halo_env/verify_controlled_results.py
  exit 0
fi

if [[ "$SUITE" == "portal" || "$SUITE" == "all" ]]; then
  ONLY_SPECS=""
  IFS=',' read -ra _REPS <<< "$PORTAL_REPEATS"
  IFS=',' read -ra _SEEDS <<< "$PORTAL_SEEDS"
  for r in "${_REPS[@]}"; do
    for s in "${_SEEDS[@]}"; do
      spec="portal_frame_drill:${s}:${r}"
      ONLY_SPECS="${ONLY_SPECS:+${ONLY_SPECS},}${spec}"
    done
  done
  run_cmd env MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL_BIN" run competition/minecraft/deploy/modal_eval.py \
    --run "${RUN_NAME}-portal" \
    --serve "$MODEL" \
    --only "$ONLY_SPECS" \
    --shards 6 \
    --history-turns 0 \
    --keep-last-observations 3 \
    --temperature "$TEMPERATURE" \
    --out "$OUT_DIR"
fi

if [[ "$SUITE" == "gameplay" || "$SUITE" == "all" ]]; then
  run_cmd env MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL_BIN" run competition/minecraft/deploy/modal_eval.py \
    --run "$RUN_NAME" \
    --serve "$MODEL" \
    --tasks wood_age,stone_age,smelting,iron_age \
    --seeds 6 \
    --repeats 2 \
    --shards 12 \
    --history-turns 0 \
    --keep-last-observations 3 \
    --temperature "$TEMPERATURE" \
    --out "$OUT_DIR"
fi

if [[ "$SUITE" == "qa50" || "$SUITE" == "all" ]]; then
  run_cmd env MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL_BIN" run competition/minecraft/deploy/modal_eval_qa_100.py \
    --benchmark competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json \
    --checkpoints "$MODEL" \
    --out "$OUT_DIR/${RUN_NAME}_qa50_results.json"
fi
