#!/usr/bin/env bash
# LOCAL debug variant of the HF smoke for the desktop's single 5090: tiny model
# (Qwen3-0.6B), trainer + rollout server sharing GPU 0, fake game backend.
# Purpose: reproduce the EnvironmentActor GCS class-load crash locally, where it
# can be debugged with full visibility and zero cost.
#
#   bash hf_smoke_local.sh smoke
#
# Uses the repo-root .venv (uv sync --frozen stack) for the trainer and the
# desktop's synced trainer environment conventions from campaign_runner.sh.
set -euo pipefail

mode=${1:-smoke}
case "$mode" in *train*) mode=train ;; *) mode=smoke ;; esac

ROOT=/home/chrissi/halo-private
MC=$ROOT/competition/minecraft
SCRATCH=/home/chrissi/scratch-local
GAME_PORT=8766
MODEL=Qwen/Qwen3-0.6B
export HF_HOME=${HF_HOME:-/scratch-local/hf}
export HALO_DATA_ROOT=$SCRATCH
export TMPDIR=$SCRATCH/tmp
mkdir -p "$SCRATCH/tmp" "$SCRATCH/logs" "$SCRATCH/checkpoints" "$HF_HOME"
cd "$ROOT"

log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

# ── trainer env: the desktop's synced venv ───────────────────────────────────
PYTHON_ENV=$ROOT/.venv/bin/python
export PYTHONPATH="$ROOT:$ROOT/competition/minecraft"
export DIST_NCCL_TIMEOUT_MINUTES=60
export NCCL_IB_DISABLE=1
export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME="^docker,veth,lo"

if [ "$mode" = smoke ]; then
  overrides=(--max_steps=3 --eval_on_start=false --eval_strategy=no --save_steps=3 \
             --save_total_limit=1 --report_to=none --output_dir=$SCRATCH/checkpoints/mc-local-smoke \
             )
  game_backend=fake
  tasks=(wood_age stone_age smelting iron_age)
else
  overrides=(--save_steps=15 --report_to=none --output_dir=$SCRATCH/checkpoints/mc-local-train)
  game_backend=fake
  tasks=(wood_age stone_age smelting iron_age)
fi

# ── game service ─────────────────────────────────────────────────────────────
log "game service (fake) on port $GAME_PORT"
PYTHONPATH="$ROOT/competition/minecraft" python3 -m mcgame.server --backend "$game_backend" --port "$GAME_PORT" \
  >> "$SCRATCH/logs/game.log" 2>&1 &
game_pid=$!
trap 'kill "$game_pid" 2>/dev/null || true' EXIT
deadline=$((SECONDS + 120))
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$GAME_PORT/v1/health', timeout=5)" 2>/dev/null; do
  [ "$SECONDS" -lt "$deadline" ] || { log "game service never got healthy"; tail -20 "$SCRATCH/logs/game.log" >&2 || true; exit 1; }
  sleep 3
done
log "game service healthy"

# ── dataset ──────────────────────────────────────────────────────────────────
PYTHONPATH="$ROOT/competition/minecraft" python3 "$MC/halo_env/build_dataset.py" \
  --out "$SCRATCH/minecraft-tasks" --tasks "${tasks[@]}"

# ── run config: tiny model, no gpt-oss-scoped keys ───────────────────────────
run_config=$SCRATCH/minecraft-$mode.yaml
python3 - "$MC/halo_env/configs/gptoss-20b-minecraft-lora.yaml" "$run_config" "$SCRATCH/minecraft-tasks" "$GAME_PORT" <<'PY'
import re
import sys
src, dst, dataset_dir, port = sys.argv[1:5]
text = open(src).read()
text = text.replace("- <dataset dir written by build_dataset.py>", f"- {dataset_dir}/train.jsonl")
text = text.replace("http://localhost:8765", f"http://localhost:{port}")
text = text.replace("unsloth/gpt-oss-20b-BF16", "Qwen/Qwen3-0.6B")
# Drop gpt-oss-scoped keys a Qwen run must not carry.
text = text.replace("reset_sinks: false\n", "")
# R3 capture is unavailable outside the halo:vllm image env; standard IS correction.
text = text.replace("routing_replay: rollout", "routing_replay: none")
text = text.replace("merge_expert_lora_on_save: true", "merge_expert_lora_on_save: false")
text = text.replace("lora_modules_to_save: [embed_tokens, lm_head]\n", "")
text = text.replace("lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj]",
                    "lora_target_modules: [q_proj, k_proj, v_proj, o_proj]")
text = text.replace('rollout_stop_tokens: ["<|call|>"]\n', "")
text = re.sub(r'^rollout_reasoning_end_token:.*\n', "", text, flags=re.M)
# Single rollout server, TP=1, sharing GPU 0 with the trainer.
text = text.replace(
    '- url: "http://localhost:8000"\n  group_port: 51216\n'
    '- url: "http://localhost:8001"\n  group_port: 51217',
    '- url: "http://localhost:8000"\n  group_port: 51216')
open(dst, "w").write(text)
PY

# ── vLLM rollout server (desktop's pulled halo:vllm image env, GPU 0 shared) ─
# The desktop runs the server from the LOCAL halo:vllm image python so the
# patched vLLM (gpt-oss parsers, harmony template) matches the HF stack.
export VLLM_SERVER_DEV_MODE=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
log "starting vLLM rollout server on GPU 0 (shared with trainer)"
# Full GPU visibility: a single-GPU CDI device hides the peer topology the weight-sync
# NCCL group needs (invalid usage), so expose the GPU both ways and pin each process.
CUDA_VISIBLE_DEVICES=setsid nohup docker run --rm --device nvidia.com/gpu=all \
  --ipc=host --network host \
  -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e HF_HOME=/home/chrissi/scratch-local/hf \
  -v $ROOT/jinja-templates:/jinja-templates:ro \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  Qwen/Qwen3-0.6B --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.25 --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' \
  --moe-backend triton --enable-prefix-caching \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser qwen3 \
  --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  </dev/null >> "$SCRATCH/logs/vllm.log" 2>&1 &

deadline=$((SECONDS + 1800))
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; do
  [ "$SECONDS" -lt "$deadline" ] || { log "vLLM not healthy in 1800s"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1; }
  sleep 10
done
log "vLLM healthy"

# ── trainer (GPU 0, eager attention, 1 process) ──────────────────────────────
overrides+=(--attn_implementation=eager)
log "trainer starting ($mode)"
exit_code=0
CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 \
"$PYTHON_ENV" -m torch.distributed.run --nproc_per_node=1 "$MC/halo_env/train.py" "$run_config" \
  "${overrides[@]}" 2>&1 | tee "$SCRATCH/logs/train.log" || exit_code=$?

log "trainer exit code $exit_code"
if [ "$mode" = smoke ]; then
  ckpt=$(find "$SCRATCH/checkpoints/mc-local-smoke" -maxdepth 2 -name "config.json" 2>/dev/null | head -1)
  log "merged save: ${ckpt:-MISSING}"
  [ -n "$ckpt" ] || exit_code=1
fi
log "done; local smoke ends (nothing bills here)"
exit "$exit_code"
