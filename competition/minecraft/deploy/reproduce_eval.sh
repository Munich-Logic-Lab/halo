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
#
# --backend local runs the portal and gameplay suites on this one node instead of Modal, with no account or token:
# Halo's public vLLM image serves the model on GPU 0 (serve_single_gpu.sh), and the game side (Paper 1.21.4, the
# Mineflayer sidecar and the agent, deploy/eval.Dockerfile) runs one shard per world in a second container. It needs
# Docker with GPU access, one GPU with 48 GB or more, about 3 GB of RAM per shard, and HALO_SCRATCH (default: the
# --out-dir) on a disk with 60 GB free for the model download. A local --model path must sit under HALO_SCRATCH.
# --llm-url with --api-key-env plays against a hosted OpenAI-compatible model instead of starting vLLM.
#   bash competition/minecraft/deploy/reproduce_eval.sh --backend local --suite portal \
#     --model "unsloth/gpt-oss-20b-BF16" --run-name final-portal-base --out-dir /tmp/halo-mc-reproduce
# Running it accepts the Minecraft EULA (https://aka.ms/MinecraftEULA).

set -euo pipefail

SUITE="verify-local"
MODEL="unsloth/gpt-oss-20b-BF16"
RUN_NAME="repro-eval"
OUT_DIR="/tmp/halo-mc-reproduce"
TEMPERATURE="1.0"
PORTAL_SEEDS="3000000,3000001,3000002,3000003,3000004,3000005"
PORTAL_REPEATS="0,1"
MODAL_BIN="${MODAL_BIN:-modal}"
BACKEND="modal"
LLM_URL=""
API_KEY_ENV=""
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
    --backend) BACKEND="$2"; shift 2 ;;
    --llm-url) LLM_URL="$2"; shift 2 ;;
    --api-key-env) API_KEY_ENV="$2"; shift 2 ;;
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

case "$BACKEND" in
  modal|local) ;;
  *) echo "Unknown --backend value: $BACKEND (expected: modal or local)" >&2; exit 2 ;;
esac
if [[ "$BACKEND" == "local" && ( "$SUITE" == "qa50" || "$SUITE" == "all" ) ]]; then
  echo "--backend local runs the portal and gameplay suites; the 50-QA suite runs on Modal (--backend modal)" >&2
  exit 2
fi
if [[ -n "$LLM_URL" && -z "$API_KEY_ENV" ]]; then
  echo "--llm-url needs --api-key-env, the variable that holds the hosted service's key" >&2
  exit 2
fi

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$OUT_DIR"
fi

if [[ "$SUITE" == "verify-local" ]]; then
  run_cmd "$PYTHON_BIN" competition/minecraft/halo_env/verify_controlled_results.py
  exit 0
fi

LOCAL_READY=0
LOCAL_VLLM=""

stop_local_vllm() {
  if [[ "$DRY_RUN" -eq 0 && -n "$LOCAL_VLLM" ]]; then docker rm -f "$LOCAL_VLLM" >/dev/null 2>&1 || true; fi
}

start_local() {  # build the game image and, unless --llm-url names a hosted model, serve --model with vLLM on GPU 0
  [[ "$LOCAL_READY" -eq 1 ]] && return
  LOCAL_READY=1
  run_cmd docker build -q -f competition/minecraft/deploy/eval.Dockerfile -t halo-mc-eval competition/minecraft
  [[ -n "$LLM_URL" ]] && return
  export HALO_SCRATCH="${HALO_SCRATCH:-$OUT_DIR}"
  local vllm_name=halo-mc-vllm
  if [[ "$DRY_RUN" -eq 0 ]]; then
    local free_gb
    free_gb=$(df -Pk "$HALO_SCRATCH" | awk 'NR==2 {print int($4 / 1048576)}')
    if [[ "$free_gb" -lt 60 ]]; then
      echo "HALO_SCRATCH=$HALO_SCRATCH has ${free_gb}G free; the model download needs 60G" >&2
      exit 1
    fi
    LOCAL_VLLM="$vllm_name"
    trap stop_local_vllm EXIT
  fi
  run_cmd env VLLM_MODEL="$MODEL" VLLM_SERVED_NAME=policy VLLM_CONTAINER_NAME="$vllm_name" \
    bash competition/minecraft/deploy/serve_single_gpu.sh
}

local_eval() {  # local_eval <run name> <shards> <local_eval.py episode arguments...>
  local run=$1 shards=$2
  shift 2
  start_local
  local url=${LLM_URL:-http://127.0.0.1:8000/v1} model=policy key_env=() key_flags=()
  if [[ -n "$LLM_URL" ]]; then
    model=$MODEL
    key_env=(-e "$API_KEY_ENV")
    key_flags=(--api-key-env "$API_KEY_ENV")
  fi
  run_cmd docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp "${key_env[@]}" \
    -v "$PWD:/workspace:ro" -v "$OUT_DIR:$OUT_DIR" -w /workspace halo-mc-eval \
    python competition/minecraft/deploy/local_eval.py --run "$run" --llm-url "$url" --model "$model" \
      "${key_flags[@]}" --shards "$shards" --history-turns 0 --keep-last-observations 3 \
      --temperature "$TEMPERATURE" --out "$OUT_DIR" "$@"
}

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
  if [[ "$BACKEND" == "local" ]]; then
    local_eval "${RUN_NAME}-portal" 6 --only "$ONLY_SPECS"
  else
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
fi

if [[ "$SUITE" == "gameplay" || "$SUITE" == "all" ]]; then
  if [[ "$BACKEND" == "local" ]]; then
    local_eval "$RUN_NAME" 12 --tasks wood_age,stone_age,smelting,iron_age --seeds 6 --repeats 2
  else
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
fi

if [[ "$SUITE" == "qa50" || "$SUITE" == "all" ]]; then
  run_cmd env MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL_BIN" run competition/minecraft/deploy/modal_eval_qa_100.py \
    --benchmark competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json \
    --checkpoints "$MODEL" \
    --out "$OUT_DIR/${RUN_NAME}_qa50_results.json"
fi
