#!/usr/bin/env bash
# HF Jobs smoke: registry-free. The job runs the PUBLIC halo:vllm image (which
# IS the patched rollout server) with the repo mounted at /repo; the trainer
# environment is built in-job by `uv sync --frozen` from the repo's own
# pyproject + uv.lock, so the trainer runs the exact locked stack with eager
# attention (Hopper has no FA4).
#
#   bash /repo/competition/minecraft/deploy/hf_smoke.sh smoke
#
# 3 trainer steps on the fake backend, one merged save, then the job exits and
# billing stops. GPU 1 = vLLM server, GPU 0 = trainer.
set -euo pipefail

mode=${1:-smoke}
case "$mode" in *train*) mode=train ;; *) mode=smoke ;; esac

ROOT=/repo
MC=$ROOT/competition/minecraft
SCRATCH=/scratch
GAME_PORT=8765
export HF_HOME=${HF_HOME:-/scratch/hf}
export HALO_DATA_ROOT=$SCRATCH
export TMPDIR=$SCRATCH/tmp
mkdir -p "$SCRATCH/tmp" "$SCRATCH/logs" "$SCRATCH/checkpoints" "$HF_HOME"
cp "$MC/halo_env/configs/gptoss-20b-minecraft-lora.yaml" "$SCRATCH/original-config.yaml"
cd "$ROOT"

log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

# The raylet starts one worker per local CPU slot and dies with EAGAIN when RLIMIT_NPROC caps it.
log "process ids $(ulimit -u), cpus $(nproc)"

# ── trainer env: the exact locked stack, built in-job ────────────────────────
log "installing uv + syncing the locked trainer environment"
export UV_PROJECT_ENVIRONMENT=/opt/trainervenv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --no-dev
PYTHON_ENV=/opt/trainervenv/bin/python

# ── game service ─────────────────────────────────────────────────────────────
log "game service (fake) on port $GAME_PORT"
PYTHONPATH="$ROOT/competition/minecraft" python3 -m mcgame.server --backend fake --port "$GAME_PORT" \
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
  --out "$SCRATCH/minecraft-tasks" --tasks wood_age stone_age smelting iron_age

# ── run config ───────────────────────────────────────────────────────────────
run_config=$SCRATCH/minecraft-$mode.yaml
python3 - "$MC/halo_env/configs/gptoss-20b-minecraft-lora.yaml" "$run_config" "$SCRATCH/minecraft-tasks" "$GAME_PORT" <<'PY'
import sys
src, dst, dataset_dir, port = sys.argv[1:5]
text = open(src).read()
text = text.replace("- <dataset dir written by build_dataset.py>", f"- {dataset_dir}/train.jsonl")
text = text.replace("http://localhost:8765", f"http://localhost:{port}")
# R3's routed-experts capture needs image-env gating that failed live; none = standard IS correction.
text = text.replace("routing_replay: rollout", "routing_replay: none")
# Single rollout server: this job runs one TP=1 server on GPU 1.
text = text.replace(
    '- url: "http://localhost:8000"\n  group_port: 51216\n'
    '- url: "http://localhost:8001"\n  group_port: 51217',
    '- url: "http://localhost:8000"\n  group_port: 51216')
open(dst, "w").write(text)
PY

# ── vLLM rollout server: the image IS Halo's patched server ─────────────────
export VLLM_SERVER_DEV_MODE=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export VLLM_ENABLE_R3=1
export NCCL_IB_DISABLE=1
export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME="^docker,veth,lo"
export NCCL_P2P_LEVEL=NVL
log "starting vLLM rollout server on GPU 1 (the image's patched vLLM)"
CUDA_VISIBLE_DEVICES=1 setsid nohup vllm serve unsloth/gpt-oss-20b-BF16 \
  --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --chat-template $ROOT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  </dev/null >> "$SCRATCH/logs/vllm.log" 2>&1 &

deadline=$((SECONDS + 1800))
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; do
  if ! pgrep -f "vllm serve" >/dev/null; then
    log "vLLM server died during startup:"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1
  fi
  [ "$SECONDS" -lt "$deadline" ] || { log "vLLM not healthy in 1800s"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1; }
  sleep 10
done
log "vLLM healthy"

# ── trainer (GPU 0, eager attention per the Hopper reference) ────────────────
overrides=(--attn_implementation=eager)
if [ "$mode" = smoke ]; then
  overrides+=(--max_steps=3 --eval_on_start=false --eval_strategy=no --save_steps=3 \
              --save_total_limit=1 --report_to=none --output_dir=$SCRATCH/checkpoints/minecraft-smoke)
else
  overrides+=(--save_steps=15 --report_to=wandb --output_dir=$SCRATCH/checkpoints/minecraft-train)
fi

log "trainer starting ($mode)"
exit_code=0
CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 \
PYTHONPATH="$ROOT:$ROOT/competition/minecraft" \
NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME="^docker,veth,lo" \
"$PYTHON_ENV" -m torch.distributed.run --nproc_per_node=1 "$MC/halo_env/train.py" "$run_config" \
  "${overrides[@]}" 2>&1 | tee "$SCRATCH/logs/train.log" || exit_code=$?

log "trainer exit code $exit_code"
if [ "$exit_code" != 0 ]; then
  # Ray's own logs name the real cause when actors die (GCS/raylet state is
  # invisible through the job log otherwise).
  for rf in /tmp/ray/session_latest/logs/gcs_server.log /tmp/ray/session_latest/logs/raylet.log; do
    [ -f "$rf" ] && { echo "── $rf (last 30) ──"; tail -30 "$rf" >&2; }
  done
fi
if [ "$mode" = smoke ]; then
  ckpt=$(find "$SCRATCH/checkpoints/minecraft-smoke" -maxdepth 2 -name "config.json" 2>/dev/null | head -1)
  log "merged save: ${ckpt:-MISSING}"
  [ -n "$ckpt" ] || exit_code=1
fi
log "done; job exits, billing stops"
exit "$exit_code"
