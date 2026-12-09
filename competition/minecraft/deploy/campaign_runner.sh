#!/usr/bin/env bash
# Campaign runner inside the HF Jobs container: game service, one vLLM rollout
# server (server env, GPU 1), the Halo trainer (base env, GPU 0).
#
#   run_campaign.sh smoke   # fake backend, 3 trainer steps, one merged save
#   run_campaign.sh train   # mineflayer backend, full config, W&B on
#
# Budget rule: the job exits when this script exits, and HF bills only while it
# runs. Nothing here loops forever.
set -euo pipefail

# The job may hand the mode through the image ENTRYPOINT in either shape
# ("smoke" or "bash /opt/campaign/run_campaign.sh smoke"); scan the arguments.
mode=smoke
case "$* " in *train*) mode=train ;; esac

ROOT=/opt/campaign
MC=$ROOT/minecraft
SCRATCH=/scratch
GAME_PORT=8765
WORLD_COUNT=${WORLD_COUNT:-8}
RCON_PASSWORD=${RCON_PASSWORD:-campaign-rcon}
export HF_HOME=${HF_HOME:-/scratch/hf}
export HALO_DATA_ROOT=$SCRATCH
export TMPDIR=$SCRATCH/tmp
mkdir -p "$SCRATCH/tmp" "$SCRATCH/logs" "$SCRATCH/checkpoints" "$HF_HOME"
cd "$ROOT"

# Every step also lands on $SCRATCH/logs/runner.log: when the host kills the
# function, the job log loses its tail, but the mounted volume keeps it.
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$SCRATCH/logs/runner.log" >&2; }

# ── trainer env (base image: torch 2.11 + FA3 + halo) ───────────────────────
export PYTHONPATH="$ROOT:$ROOT/minecraft"
export DIST_NCCL_TIMEOUT_MINUTES=60
export NCCL_IB_DISABLE=1
export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME="^docker,veth,lo"

# Hopper has no FA4: the config pins eager attention on this GPU family.
attention=(--attn_implementation=eager)
budget=${RAY_NUM_CPUS:-128}
if [ -n "${RAY_NUM_CPUS:-}" ]; then
  # A capped Ray head keeps worker prestart inside the host's budget; RAY_ADDRESS
  # makes the trainer's own ray.init connect to it instead of a full-CPU cluster.
  log "starting a capped Ray head ($RAY_NUM_CPUS CPUs)"
  ray start --head --num-cpus="$RAY_NUM_CPUS" --include-dashboard=false \
    --disable-usage-stats >> "$SCRATCH/logs/ray-head.log" 2>&1
  export RAY_ADDRESS=auto
fi
if [ "$mode" = smoke ]; then
  overrides=("${attention[@]}" --max_steps=3 --eval_on_start=false --eval_strategy=no --save_steps=3 \
             --save_total_limit=1 --report_to=none --output_dir=$SCRATCH/checkpoints/minecraft-smoke)
  game_backend=fake
  tasks=(wood_age stone_age smelting iron_age)
else
  overrides=("${attention[@]}" --save_steps=15 --report_to=wandb \
             --output_dir=$SCRATCH/checkpoints/minecraft-train)
  game_backend=mineflayer
  tasks=(wood_age stone_age smelting iron_age)
fi

# ── game service ─────────────────────────────────────────────────────────────
log "game service backend=$game_backend port=$GAME_PORT"
if [ "$game_backend" = mineflayer ]; then
  "$ROOT/minecraft/mineflayer/start_stack.sh" "$WORLD_COUNT" "$RCON_PASSWORD" >> "$SCRATCH/logs/paper.log" 2>&1 &
  stack_pid=$!
  trap 'kill "$stack_pid" 2>/dev/null || true' EXIT
fi
python3 -m mcgame.server --backend "$game_backend" --port "$GAME_PORT" \
  >> "$SCRATCH/logs/game.log" 2>&1 &
game_pid=$!
trap 'kill "${game_pid:-}" "${stack_pid:-}" 2>/dev/null || true' EXIT

deadline=$((SECONDS + 120))
until curl -fsS "http://127.0.0.1:$GAME_PORT/v1/health" >/dev/null 2>&1; do
  [ "$SECONDS" -lt "$deadline" ] || { log "game service never got healthy"; tail -5 "$SCRATCH/logs/game.log" >&2; exit 1; }
  sleep 3
done
log "game service healthy"

# ── dataset ──────────────────────────────────────────────────────────────────
log "building dataset"
python3 "$MC/halo_env/build_dataset.py" --out "$SCRATCH/minecraft-tasks" --tasks "${tasks[@]}"

# ── run config: the pinned config with campaign-local paths ─────────────────
run_config=$SCRATCH/minecraft-$mode.yaml
python3 - "$MC/halo_env/configs/gptoss-20b-minecraft-lora.yaml" "$run_config" "$SCRATCH/minecraft-tasks" "$GAME_PORT" "$budget" <<'PY'
import sys
src, dst, dataset_dir, port, budget = sys.argv[1:6]
text = open(src).read()
text = text.replace("- <dataset dir written by build_dataset.py>", f"- {dataset_dir}")
text = text.replace("http://localhost:8765", f"http://localhost:{port}")
# The R3 capture gate did not come up in the image env; none = standard IS correction.
text = text.replace("routing_replay: rollout", "routing_replay: none")
# The pool must fit the Ray head: one actor per capped CPU.
text = text.replace("rollout_actor_budget: 128", f"rollout_actor_budget: {budget}")
text = text.replace("max_concurrent_rollouts: 50", f"max_concurrent_rollouts: {budget}")
# One rollout server (TP=1, GPU 1) instead of the recipe's two TP=2 servers.
text = text.replace(
    '- url: "http://localhost:8000"\n  group_port: 51216\n'
    '- url: "http://localhost:8001"\n  group_port: 51217',
    '- url: "http://localhost:8000"\n  group_port: 51216')
open(dst, "w").write(text)
PY

# ── vLLM rollout server (server env, GPU 1) ──────────────────────────────────
server_env_python=/opt/server-env/bin/python
server_env_path=/opt/server-env/bin:/usr/local/bin:/usr/bin:/bin
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENABLE_R3=1
log "starting vLLM rollout server on GPU 1"
CUDA_VISIBLE_DEVICES=1 \
PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat:/opt/server-env/dist-packages \
PATH=$server_env_path \
VLLM_NCCL_SO_PATH=/opt/server-env/dist-packages/nvidia/nccl/lib/libnccl.so.2 \
NCCL_PIN_FILE=$ROOT/uv.lock \
setsid nohup $server_env_python -m vllm.entrypoints.openai.api_server \
  --model unsloth/gpt-oss-20b-BF16 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' \
  --moe-backend triton \
  --enable-return-routed-experts \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --chat-template $ROOT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  </dev/null >> "$SCRATCH/logs/vllm.log" 2>&1 &

deadline=$((SECONDS + 1800))
until curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; do
  if ! pgrep -f "vllm.entrypoints" >/dev/null; then
    log "vLLM server died during startup:"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1
  fi
  [ "$SECONDS" -lt "$deadline" ] || { log "vLLM not healthy in 1800s"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1; }
  sleep 10
done
log "vLLM healthy"

# ── trainer (base env, GPU 0) ────────────────────────────────────────────────
log "trainer starting ($mode), log at $SCRATCH/logs/train.log"
exit_code=0
torchrun --nproc_per_node=1 "$MC/halo_env/train.py" "$run_config" \
  "${overrides[@]}" 2>&1 | tee "$SCRATCH/logs/train.log" || exit_code=$?

# ── post-run verification ────────────────────────────────────────────────────
log "trainer exit code $exit_code"
if [ "$mode" = smoke ]; then
  ckpt=$(find "$SCRATCH/checkpoints/minecraft-smoke" -maxdepth 2 -name "config.json" 2>/dev/null | head -1)
  adapter=$(find "$SCRATCH/checkpoints/minecraft-smoke" -name "adapter_config.json" 2>/dev/null | head -1)
  log "merged save: ${ckpt:-MISSING}; adapter save: ${adapter:-MISSING}"
  [ -n "$ckpt" ] || exit_code=1
fi
log "done (exit $exit_code); job exits, billing stops"
exit "$exit_code"
