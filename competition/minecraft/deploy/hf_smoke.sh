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
case "$mode" in
  stack-only) ;; # Paper + sidecar + one real episode, no trainer and no GPU
  test) ;;      # mineflayer, a few steps, W&B: the real-game loop proved
  *train*) mode=train ;;
  *) mode=smoke ;;
esac
# smoke = fake backend, 3 steps. train = mineflayer, the full run. test = mineflayer,
# W&B on, a few steps: the real-game loop proved before the full run.
# stack-only = the real game stack alone, so a cent-level cpu job proves Paper and the sidecar first.
case "$mode" in train|test) backend_default=mineflayer ;; *) backend_default=fake ;; esac
backend=${GAME_BACKEND:-$backend_default}
# one = the vLLM server shares GPU 0 with the trainer (a single-card h200 job).
gpu_layout=${GPU_LAYOUT:-two}
if [ "$gpu_layout" = one ]; then
  # One card must hold both: the BF16 20B needs ~40 GB of weights before its KV cache,
  # so the server's share stays just under what the trainer's LoRA backward needs.
  server_cuda=0; train_cuda=0; server_mem=${VLLM_MEM_FRACTION:-0.55}
else
  server_cuda=1; train_cuda=0; server_mem=0.85
fi

ROOT=/repo
MC=$ROOT/competition/minecraft
SCRATCH=/scratch
# Checkpoints go to local disk first and reach the bucket through the Hub API after
# training: the FUSE-mounted bucket stops committing when the container exits, so a
# streamed 42 GB save lands half-written. OUTPUT_ROOT stays the save target.
OUTPUT_ROOT=${OUTPUT_ROOT:-$SCRATCH/checkpoints}
BUCKET_DEST=${BUCKET_DEST:-}  # chrissi/halo-runs; empty = no upload
# The trainer refuses a non-empty output_dir, and a bucket keeps earlier attempts,
# so each run writes to its own directory named after the job.
RUN_SUFFIX="-${JOB_ID:-run-$(date -u +%H%M%S)}"
GAME_PORT=8765
# The image's own interpreter; the trainer env replaces it after a sync.
GAME_PYTHON=${GAME_PYTHON:-/usr/bin/python3}  # the image's own interpreter; nothing to put on PATH
export HF_HOME=${HF_HOME:-/scratch/hf}
export HALO_DATA_ROOT=$SCRATCH
export TMPDIR=$SCRATCH/tmp
mkdir -p "$SCRATCH/tmp" "$SCRATCH/logs" "$OUTPUT_ROOT" "$HF_HOME"
cp "$MC/halo_env/configs/gptoss-20b-minecraft-lora.yaml" "$SCRATCH/original-config.yaml"
cd "$ROOT"

log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

log "process ids $(ulimit -u), cpus $(nproc), cpu quota $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"

# ── Ray inside this sandbox ──────────────────────────────────────────────────
# The host reports more CPUs than the job's quota. Ray sizes its worker pool and
# every thread pool from that count, so a pool sized for the host spans beyond
# the quota and its workers never register inside the 60 s timeout. The head is
# capped instead, and these settings keep the start-up burst and thread pools
# small (every name is a RAY_CONFIG or CLI knob of ray 2.58.0).
export RAY_NUM_CPUS=${RAY_NUM_CPUS:-16}
export RAY_worker_maximum_startup_concurrency=4
export RAY_worker_register_timeout_seconds=600
export RAY_num_server_call_thread=1
export RAY_gcs_server_rpc_client_thread_num=1
export RAY_gcs_server_rpc_server_thread_num=1
export RAY_worker_num_grpc_internal_threads=1
export RAY_prestart_worker_first_driver=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=$OMP_NUM_THREADS

# ── the Python the game stack runs on ────────────────────────────────────────
# The game side needs httpx, not the training stack: on a 16 GB CPU-only job a
# full `uv sync` fills memory and the runner dies without a message.
if [ "$mode" = stack-only ]; then
  # The server image has no JVM and no Node, and the sidecar builds a native module,
  # so the stack tools come from the distribution: build-essential is what its gyp needs.
  log "installing the game stack's JVM and Node 22"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >> "$SCRATCH/logs/apt.log" 2>&1
  apt-get install -y -qq --no-install-recommends \
    openjdk-21-jre-headless build-essential python3-dev ca-certificates curl gnupg \
    >> "$SCRATCH/logs/apt.log" 2>&1 \
    || { log "apt failed"; tail -20 "$SCRATCH/logs/apt.log" >&2; exit 1; }
  # Ubuntu 24.04's node 18 sits under mineflayer's >=22 floor, so Node comes from NodeSource.
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >> "$SCRATCH/logs/nodesource.log" 2>&1 \
    || { log "nodesource setup failed"; tail -20 "$SCRATCH/logs/nodesource.log" >&2; exit 1; }
  apt-get install -y -qq nodejs >> "$SCRATCH/logs/apt.log" 2>&1 \
    || { log "nodejs install failed"; tail -20 "$SCRATCH/logs/apt.log" >&2; exit 1; }
  log "java: $(java -version 2>&1 | head -1) node: $(node -v) npm: $(npm -v) python: $("$GAME_PYTHON" --version 2>&1)"
else
  # The GPU jobs run the real game when the backend is mineflayer, so they need
  # the JVM and Node 22 the same way the stack-only job does.
  if [ "$backend" = mineflayer ]; then
    log "installing the game stack's JVM and Node 22"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >> "$SCRATCH/logs/apt.log" 2>&1
    apt-get install -y -qq --no-install-recommends \
      openjdk-21-jre-headless build-essential python3-dev ca-certificates curl gnupg \
      >> "$SCRATCH/logs/apt.log" 2>&1 \
      || { log "apt failed"; tail -20 "$SCRATCH/logs/apt.log" >&2; exit 1; }
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >> "$SCRATCH/logs/nodesource.log" 2>&1 \
      || { log "nodesource setup failed"; tail -20 "$SCRATCH/logs/nodesource.log" >&2; exit 1; }
    apt-get install -y -qq nodejs >> "$SCRATCH/logs/apt.log" 2>&1 \
      || { log "nodejs install failed"; tail -20 "$SCRATCH/logs/apt.log" >&2; exit 1; }
  fi

  # ── trainer env: the exact locked stack, built in-job ──────────────────────
  log "installing uv + syncing the locked trainer environment"
  export UV_PROJECT_ENVIRONMENT=/opt/trainervenv
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  # causal-conv1d has no prebuilt wheel for this platform and its source build
  # needs nvcc: the desktop venv drops it the same way and halo's dispatch
  # falls back to a torch implementation.
  uv sync --frozen --no-dev --no-install-package causal-conv1d
  # TRAIN_ATTN=fa4 (Blackwell only): FA4 carries gpt-oss's live sinks and packs rows, which eager
  # refuses. The wheel and the cutlass-dsl/quack pins are the halo:blackwell image's (Dockerfile).
  if [ "${TRAIN_ATTN:-eager}" = fa4 ]; then
    log "installing FlashAttention-4 into the trainer environment"
    trainer_python=$UV_PROJECT_ENVIRONMENT/bin/python
    torch_before=$("$trainer_python" -c "import torch; print(torch.__version__)")
    # --no-deps: the locked environment has FA4's other requirements, and resolving them would pull PyPI's cu12 torch
    # over the locked cu130 build.
    uv pip install --python "$trainer_python" --no-deps "flash-attn-4==4.0.0b37"
    uv pip install --python "$trainer_python" --reinstall --no-deps \
      nvidia-cutlass-dsl==4.6.2 nvidia-cutlass-dsl-libs-base==4.6.2 nvidia-cutlass-dsl-libs-core==4.6.2 \
      nvidia-cutlass-dsl-libs-cu13==4.6.2 quack-kernels==0.6.4
    "$trainer_python" -c "import torch, torchvision, cutlass.cute.nvgpu; from flash_attn.cute import flash_attn_func"
    torch_after=$("$trainer_python" -c "import torch; print(torch.__version__)")
    [ "$torch_after" = "$torch_before" ] || { log "the FA4 install changed torch $torch_before -> $torch_after"; exit 1; }
  fi
fi
PYTHON_ENV_DIR=${UV_PROJECT_ENVIRONMENT:-/usr}
PYTHON_ENV=$PYTHON_ENV_DIR/bin/python
export PATH="$PYTHON_ENV_DIR/bin:$PATH"

# ── the game stack ───────────────────────────────────────────────────────────
# The game stack runs with the repo on PYTHONPATH, but the vLLM server that starts
# LATER in this same shell must not: the image's patched site-packages are its only
# halo, and a repo copy ahead of them would load two ncclUniqueId classes into one
# process and fail the weight-sync init. The stack's PYTHONPATH is scoped below.
game_pythonpath="$ROOT:$ROOT/competition/minecraft${PYTHONPATH:+:$PYTHONPATH}"
# One actor holds one bot in one world, and the sidecar refuses a reset when every
# world is full, so the world count follows the actor pool.
WORLD_COUNT=${WORLD_COUNT:-$RAY_NUM_CPUS}
RCON_PASSWORD=${RCON_PASSWORD:-campaign-rcon}
stack_pid=
if [ "$backend" = mineflayer ]; then
  log "Paper x$WORLD_COUNT + Mineflayer sidecar (log: $SCRATCH/logs/paper.log)"
  PYTHONPATH="$game_pythonpath" bash "$MC/mineflayer/start_stack.sh" "$WORLD_COUNT" "$RCON_PASSWORD" \
    >> "$SCRATCH/logs/paper.log" 2>&1 &
  stack_pid=$!
  trap 'kill "${game_pid:-}" "${stack_pid:-}" 2>/dev/null || true' EXIT
  # The sidecar starts only after every world opened its port, so its wait must
  # cover the whole fleet bring-up: 64 cold JVMs can take 15+ minutes.
  deadline=$((SECONDS + 900 + WORLD_COUNT * 12))
  # SIDECARS splits the worlds over that many sidecars on consecutive ports (start_stack.sh); the last one
  # opens its port only after the stack started them all.
  last_sidecar_port=$(( ${SIDECAR_PORT:-8780} + ${SIDECARS:-1} - 1 ))
  until (echo >/dev/tcp/127.0.0.1/"$last_sidecar_port") 2>/dev/null; do
    if ! kill -0 "$stack_pid" 2>/dev/null; then
      log "the Paper/sidecar stack died:"; tail -40 "$SCRATCH/logs/paper.log" >&2; exit 1
    fi
    [ "$SECONDS" -lt "$deadline" ] || { log "sidecar not up in 900s"; tail -40 "$SCRATCH/logs/paper.log" >&2; exit 1; }
    sleep 10
  done
  log "sidecar up"
fi

log "game service ($backend) on port $GAME_PORT"
backend_options=()
if [ "$backend" = mineflayer ]; then
  sidecar_urls=$(python3 -c "print(','.join(f'http://127.0.0.1:{${SIDECAR_PORT:-8780} + s}' for s in range(${SIDECARS:-1})))")
  # START_CONCURRENCY staggers episode starts: each start generates fresh terrain, and 32 at once ran past the
  # bot's 10 s chunk wait for more than half of a round.
  backend_options=(--option "url=$sidecar_urls" --option "max_concurrent_starts=${START_CONCURRENCY:-4}")
fi
PYTHONPATH="$game_pythonpath" python3 -m mcgame.server --backend "$backend" --port "$GAME_PORT" "${backend_options[@]}" \
  >> "$SCRATCH/logs/game.log" 2>&1 &
game_pid=$!
trap 'kill "${game_pid:-}" "${stack_pid:-}" 2>/dev/null || true' EXIT
deadline=$((SECONDS + 120))
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$GAME_PORT/v1/health', timeout=5)" 2>/dev/null; do
  [ "$SECONDS" -lt "$deadline" ] || { log "game service never got healthy"; tail -20 "$SCRATCH/logs/game.log" >&2 || true; exit 1; }
  sleep 3
done
log "game service healthy"

# ── stack-only: one real episode through the service, then stop ──────────────
if [ "$mode" = stack-only ]; then
  log "playing one episode on the $backend backend"
  set +e
  PYTHONPATH="$game_pythonpath" python3 "$MC/deploy/stack_probe.py" --port "$GAME_PORT"
  code=$?
  set -e
  log "stack-only exit code $code"
  exit "$code"
fi

# ── dataset ──────────────────────────────────────────────────────────────────
# TRAIN_WEIGHTS ("smelting=0.35 iron_age=0.4 ...") sets the task mix over TRAIN_ROWS rows; unset, every task gets
# the same 200 seeds.
if [ -n "${TRAIN_WEIGHTS:-}" ]; then
  # shellcheck disable=SC2086 # one task=share pair per word
  dataset_args=(--train-rows "${TRAIN_ROWS:-2000}" --weights $TRAIN_WEIGHTS)
else
  dataset_args=(--tasks wood_age stone_age smelting iron_age)
fi
PYTHONPATH="$game_pythonpath" python3 "$MC/halo_env/build_dataset.py" --out "$SCRATCH/minecraft-tasks" "${dataset_args[@]}"

# BASE_MODEL: the checkpoint both the trainer and the rollout server load, e.g. the SFT warm start's merged save.
BASE_MODEL=${BASE_MODEL:-unsloth/gpt-oss-20b-BF16}

# report_to is a list-typed field, so it rides the YAML, not the CLI.
report_to="wandb"
if [ -z "${WANDB_API_KEY:-}" ]; then
  log "WANDB_API_KEY is unset: training without W&B telemetry"
  report_to="none"
fi

# ── run config ───────────────────────────────────────────────────────────────
run_config=$SCRATCH/minecraft-$mode.yaml
python3 - "$MC/halo_env/configs/gptoss-20b-minecraft-lora.yaml" "$run_config" "$SCRATCH/minecraft-tasks" "$GAME_PORT" "$RAY_NUM_CPUS" "$report_to" "$BASE_MODEL" <<'PY'
import os, sys
src, dst, dataset_dir, port, budget, report_to, base_model = sys.argv[1:8]
text = open(src).read()
text = text.replace("model_name_or_path: unsloth/gpt-oss-20b-BF16", f"model_name_or_path: {base_model}")
text = text.replace("- <dataset dir written by build_dataset.py>", f"- {dataset_dir}/train.jsonl")
text = text.replace("http://localhost:8765", f"http://localhost:{port}")
# R3's routed-experts capture needs image-env gating that failed live; none = standard IS correction.
text = text.replace("routing_replay: rollout", "routing_replay: none")
# Single rollout server: this job runs one TP=1 server on GPU 1.
text = text.replace(
    '- url: "http://localhost:8000"\n  group_port: 51216\n'
    '- url: "http://localhost:8001"\n  group_port: 51217',
    '- url: "http://localhost:8000"\n  group_port: 51216')
# The pool must fit the capped head, one actor per Ray CPU, and the trainer
# joins that head instead of starting a cluster sized by the host's CPU count.
text = text.replace("rollout_actor_budget: 128", f"rollout_actor_budget: {budget}")
text = text.replace("max_concurrent_rollouts: 50", f"max_concurrent_rollouts: {budget}")
# An eval round must fit the in-flight cap, so it follows the capped pool too.
text = text.replace("eval_rollout_batch_size: 50", f"eval_rollout_batch_size: {budget}")
# report_to already sits in the config: replace it, or ruamel refuses the duplicate key.
text = text.replace('report_to: ["none"]', f"report_to: [\"{report_to}\"]")
# A preset head (ray_address: auto) is the HF shape: the sandbox reports more CPUs
# than its quota, so a capped CLI head keeps the pool inside it. On a host whose
# CPU count is real (Modal), Halo's own in-process init is the simpler head.
if os.environ.get("RAY_ADDRESS") == "auto":
    text += "\nray_address: auto\n"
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
log "starting vLLM rollout server on GPU $server_cuda (memory fraction $server_mem)"
# The HF image has vllm on PATH; the campaign image keeps it under /opt/server-env.
vllm_bin=${VLLM_BIN:-vllm}
command -v "$vllm_bin" >/dev/null 2>&1 || vllm_bin=/opt/server-env/bin/vllm
# The campaign image's server packages ride PYTHONPATH too; on the HF image this
# is already the interpreter's own path and the assignment is harmless.
if [ -d /opt/server-env/lib/python3.12/dist-packages ]; then
  server_pythonpath="/opt/vllm_patches:/opt/server-env/lib/python3.12/dist-packages"
else
  server_pythonpath="${PYTHONPATH:-}"
fi
CUDA_VISIBLE_DEVICES=$server_cuda PYTHONPATH="$server_pythonpath" setsid nohup "$vllm_bin" serve "$BASE_MODEL" \
  --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization "$server_mem" --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --chat-template $ROOT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  </dev/null >> "$SCRATCH/logs/vllm.log" 2>&1 &

deadline=$((SECONDS + 1800))
# A grace window first: pgrep can run before the exec even lands, and a healthy
# server then dies on a false negative.
grace_until=$((SECONDS + 30))
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; do
  # The pattern matches both "vllm serve" and "/opt/server-env/bin/vllm serve".
  if [ "$SECONDS" -ge "$grace_until" ] && ! pgrep -f "vllm serve" >/dev/null; then
    log "vLLM server died during startup:"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1
  fi
  [ "$SECONDS" -lt "$deadline" ] || { log "vLLM not healthy in 1800s"; tail -40 "$SCRATCH/logs/vllm.log" >&2; exit 1; }
  sleep 10
done
log "vLLM healthy"

# ── trainer (GPU 0, eager attention per the Hopper reference) ────────────────
# Hopper has no FA4 and the job's venv has no FA2, so eager (run_node.sh's Hopper choice).
# Environmental rows carry no config max_length; max_train_row_tokens is the bound that
# keeps an eager backward inside one 140 GB card. 16384 OOM'd live (the first 16k row
# asked for 30.9 GiB with 30.7 free): eager materializes the heads x T x T score
# matrix in fp32 for backward, a transient the flash-family activation table does not
# model. 12288 then survived a full step but OOM'd on step 2 with 24 GiB reserved and
# unallocated: eager's per-shape transients fragment the caching allocator, so
# expandable_segments lets the reserve grow back, and 10240 leaves the 15 GiB
# transient real headroom beside the 109 GiB steady state.
MAX_TRAIN_ROW_TOKENS=${MAX_TRAIN_ROW_TOKENS:-10240}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
case "${TRAIN_ATTN:-eager}" in
  eager) attn=eager ;;
  fa4) attn=flash_attention_4 ;;  # the config's own choice, on B200s
  *) log "TRAIN_ATTN must be eager or fa4, got $TRAIN_ATTN"; exit 1 ;;
esac
overrides=(--attn_implementation=$attn --max_train_row_tokens=$MAX_TRAIN_ROW_TOKENS --gradient_checkpointing=true)
# W&B holds the live curves; its key arrives as a secret, never on the command line.
# Halo sets WANDB_PROJECT from project_name, so the project is named here, not by an env var.
case "$mode" in
  smoke)
    overrides+=(--max_steps=3 --eval_on_start=false --eval_strategy=no --save_steps=3 \
                --save_total_limit=1 --output_dir=$OUTPUT_ROOT/minecraft-smoke$RUN_SUFFIX) ;;
  test)
    # A few real-game steps with W&B and a merged save: the proof before the full run.
    overrides+=(${TEST_MAX_STEPS:+--max_steps=$TEST_MAX_STEPS} --eval_on_start=false --eval_strategy=no \
                --save_steps=${TEST_SAVE_STEPS:-3} --save_total_limit=1 \
                --output_dir=$OUTPUT_ROOT/minecraft-test$RUN_SUFFIX) ;;
  train)
    # TRAIN_MAX_STEPS caps the run when the platform window, not the schedule, ends it;
    # unset runs the config's own 300. RESUME_FROM (a run suffix, e.g. 193015) resumes
    # the same output dir from its last checkpoint after a kill.
    resume_args=()
    if [ -n "${RESUME_FROM:-}" ]; then
      out_dir=$OUTPUT_ROOT/minecraft-train-run-$RESUME_FROM
      last_ckpt=$(find "$out_dir" -maxdepth 1 -name 'checkpoint-*' -type d 2>/dev/null | sort -V | tail -1)
      [ -n "$last_ckpt" ] || { log "resume: no checkpoint under $out_dir"; exit 1; }
      log "resuming $out_dir from $last_ckpt"
      resume_args+=(--resume_from_checkpoint="$last_ckpt" --output_dir="$out_dir")
    else
      resume_args+=(--output_dir=$OUTPUT_ROOT/minecraft-train$RUN_SUFFIX)
    fi
    # eval_on_start=false: the step-0 eval spends ten minutes and tells nothing the
    # banked parity baseline has not. eval_steps 50 from the config never fires in a
    # 30-step window, so no eval round runs mid-flight either.
    overrides+=(${TRAIN_MAX_STEPS:+--max_steps=$TRAIN_MAX_STEPS} --eval_on_start=false \
                --save_steps=15 --save_total_limit=3 "${resume_args[@]}") ;;
esac
overrides+=(--project_name=halo-minecraft)
# TRAIN_OVERRIDES: more trainer flags, one --key=value per word (e.g. --packed_microbatch_tokens=65536). Each one
# replaces a flag of the same key set above, since Halo refuses a key given twice.
for flag in ${TRAIN_OVERRIDES:-}; do
  kept=()
  for existing in "${overrides[@]}"; do
    [ "${existing%%=*}" = "${flag%%=*}" ] || kept+=("$existing")
  done
  overrides=("${kept[@]}" "$flag")
done
export WANDB_ENTITY=${WANDB_ENTITY:-munich-logic-lab}

# Ray workers inherit the ray head daemon's environment, so the trainer's paths go on
# PATH and PYTHONPATH before the head starts, or an actor cannot import the env factory.
export PYTHONPATH="$ROOT:$ROOT/competition/minecraft${PYTHONPATH:+:$PYTHONPATH}"
# A preset head is the HF shape: the sandbox reports more CPUs than its quota,
# so a capped head keeps the pool inside it. Only export RAY_ADDRESS when a head
# actually came up; with none running, Halo's own in-process ray.init is the head
# and the trainer must not try to join one.
if [ "${RAY_ADDRESS:-}" = auto ] || [ -n "${FORCE_RAY_HEAD:-}" ]; then
  log "starting a capped Ray head ($RAY_NUM_CPUS CPUs)"
  if "$PYTHON_ENV_DIR/bin/ray" start --head --num-cpus="$RAY_NUM_CPUS" \
       --include-dashboard=false --disable-usage-stats \
       > "$SCRATCH/logs/ray-head.log" 2>&1; then
    log "ray head up via the CLI"
    export RAY_ADDRESS=auto
  else
    log "ray start CLI failed:"; tail -20 "$SCRATCH/logs/ray-head.log" >&2
    log "falling back to an in-process head"
    "$PYTHON_ENV" - <<'RAYPY' > "$SCRATCH/logs/ray-head.log" 2>&1 &
import os, time
import ray
ray.init(num_cpus=int(os.environ["RAY_NUM_CPUS"]), include_dashboard=False, ignore_reinit_error=True)
time.sleep(10**9)  # hold the head open for the trainer's lifetime
RAYPY
    ray_bg_pid=$!
    trap 'kill "${game_pid:-}" "${stack_pid:-}" "${ray_bg_pid:-}" 2>/dev/null || true' EXIT
    head_up=false
    for _ in $(seq 1 60); do
      if "$PYTHON_ENV" -c "import ray; ray.init(address='auto', ignore_reinit_error=True)" >/dev/null 2>&1; then
        head_up=true; break
      fi
      sleep 5
    done
    if [ "$head_up" = true ]; then
      log "in-process ray head up"
      export RAY_ADDRESS=auto
    else
      log "no ray head could start; the trainer will init its own"
    fi
  fi
fi

log "trainer starting ($mode)"
# Defaults a single-process torchrun launch needs: online mode, a longer service
# wait, and a thread-backed service instead of a forked process.
export WANDB_MODE=${WANDB_MODE:-run}
export WANDB_SERVICE_WAIT=300
export WANDB_START_METHOD=${WANDB_START_METHOD:-thread}
# A job without the W&B secret still trains: the run logs locally and reports "none".
# report_to is a list-typed field, so it rides the YAML, not the CLI.
report_to="wandb"
if [ -z "${WANDB_API_KEY:-}" ]; then
  log "WANDB_API_KEY is unset: training without W&B telemetry"
  report_to="none"
fi
exit_code=0
CUDA_VISIBLE_DEVICES=$train_cuda DIST_NCCL_TIMEOUT_MINUTES=60 \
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
  # The sidecar's own log names a connection drop the game service only sees as a 500.
  for gf in /scratch/paper/sidecar.log /scratch/paper/npm.log /scratch/logs/game.log; do
    [ -f "$gf" ] && { echo "── $gf (last 40) ──"; tail -40 "$gf" >&2; }
  done
fi
# The newest save wins: OUTPUT_ROOT keeps earlier runs on a volume, and an old
# checkpoint would make the shard check pass on last attempt's files.
ckpt=$(find "$OUTPUT_ROOT" -path "*minecraft-$mode$RUN_SUFFIX*checkpoint-*/config.json" 2>/dev/null | sort -V | tail -1)
log "merged save: ${ckpt:-MISSING}"
if [ -z "$ckpt" ]; then
  exit_code=1
else
  # The merged save streams its shards for minutes after the trainer exits 0,
  # so wait for the full set instead of checking once.
  shard_dir=$(dirname "$ckpt")
  for _ in $(seq 1 60); do
    # This run's shards: the find matches only files whose numbered suffix sits
    # inside this checkpoint directory, never another run's on the same volume.
    shards=$(find "$shard_dir" -maxdepth 1 -name "model-*.safetensors" | wc -l)
    [ "$shards" -ge 5 ] && break
    sleep 10
  done
  log "merged shards: $shards"
  if [ "$shards" -lt 5 ]; then
    log "the save is incomplete: fewer than 5 shards after 10 minutes"
    exit_code=1
  elif [ -n "$BUCKET_DEST" ]; then
    # The API upload blocks until the bucket holds every byte, unlike the FUSE mount.
    dest_dir=$(dirname "${ckpt#$OUTPUT_ROOT/}")
    log "uploading checkpoint to hf://buckets/$BUCKET_DEST/$dest_dir"
    hf buckets sync "$(dirname "$ckpt")" "hf://buckets/$BUCKET_DEST/$dest_dir" \
      >> "$SCRATCH/logs/upload.log" 2>&1 \
      || { log "bucket upload failed"; tail -20 "$SCRATCH/logs/upload.log" >&2; exit_code=1; }
    log "checkpoint uploaded"
  fi
fi
log "done; job exits, billing stops"
exit "$exit_code"
