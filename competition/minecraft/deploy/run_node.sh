#!/usr/bin/env bash
# Runs the Minecraft GRPO stack on one rented 8-GPU node (H100, H200, B200 or B300): the game service, two vLLM
# servers (TP=2 on GPUs 4-7) and the Halo trainer on GPUs 0-3, as in Halo's gpt-oss code-contests recipe.
#
#   HALO_SCRATCH=/path/on/a/large/volume bash competition/minecraft/deploy/run_node.sh smoke   # tests + 3 steps
#   HALO_SCRATCH=/path/on/a/large/volume bash competition/minecraft/deploy/run_node.sh train   # the full run
#
# GAME_BACKEND picks the game backend (default fake). Logs go to $HALO_SCRATCH/minecraft-<mode>.log.
set -euo pipefail

mode=${1:?usage: run_node.sh smoke|train}
case "$mode" in smoke|train) ;; *) echo "mode must be smoke or train, got $mode" >&2; exit 2 ;; esac
: "${HALO_SCRATCH:?set HALO_SCRATCH to a directory on a large volume (check with df -h)}"
cd "$(git rev-parse --show-toplevel)"

export VLLM_IMAGE=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}
game_port=${GAME_PORT:-8765}
game_backend=${GAME_BACKEND:-fake}
config=competition/minecraft/halo_env/configs/gptoss-20b-minecraft-lora.yaml
dataset=$HALO_SCRATCH/minecraft-tasks
run_config=$HALO_SCRATCH/minecraft-$mode.yaml
log=$HALO_SCRATCH/minecraft-$mode.log
pythonpath=/workspace:/workspace/competition/minecraft

# Hopper's image has no FA4, so gpt-oss falls back to eager attention there.
capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "${capability%%.*}" = 9 ]; then
  train_image=${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper}; attention=(--attn_implementation=eager)
else
  train_image=${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell}; attention=()
fi

gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$gpus" -ge 8 ] || { echo "needs 8 GPUs, found $gpus" >&2; exit 1; }
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$busy" -eq 0 ] || { echo "GPUs already run $busy processes; free them first" >&2; exit 1; }
free_gb=$(df -BG --output=avail "$HALO_SCRATCH" | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 200 ] || { echo "$HALO_SCRATCH has ${free_gb}G free; needs 200G for the model and checkpoints" >&2; exit 1; }
mkdir -p "$HALO_SCRATCH/tmp"

in_image() {  # in_image <command...>: run in the trainer image with the checkout at /workspace
  docker run --rm --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 \
    -e PYTHONPATH="$pythonpath" -e HF_HOME="$HALO_SCRATCH/hf" -e HALO_DATA_ROOT="$HALO_SCRATCH" \
    -e TMPDIR="$HALO_SCRATCH/tmp" -v "$PWD:/workspace" -v "$HALO_SCRATCH:$HALO_SCRATCH" -w /workspace \
    "$@"
}

wait_for() {  # wait_for <url> <seconds>
  local deadline=$((SECONDS + $2))
  until curl -fsS "$1" >/dev/null 2>&1; do
    [ "$SECONDS" -lt "$deadline" ] || { echo "no answer from $1 after $2 s" >&2; exit 1; }
    sleep 5
  done
}

echo "== tests in $train_image"
in_image "$train_image" python -m unittest discover -s competition/minecraft/tests

echo "== game service ($game_backend)"
GAME_BACKEND=$game_backend GAME_PORT=$game_port \
  docker compose -f competition/minecraft/deploy/compose.yaml up -d --build
wait_for "http://localhost:$game_port/v1/health" 120

echo "== dataset at $dataset"
in_image "$train_image" python competition/minecraft/halo_env/build_dataset.py --out "$dataset" \
  --tasks wood_age stone_age smelting iron_age into_the_nether blaze_hunt pearl_hunt find_the_end dragon_fight
sed "s|^- <dataset dir written by build_dataset.py>|- $dataset|; s|http://localhost:8765|http://localhost:$game_port|" \
  "$config" > "$run_config"

echo "== vLLM servers on GPUs 4-7"
for i in 0 1; do
  VLLM_PORT=$((8000 + i)) VLLM_CUDA_DEVICES=$((4 + 2 * i)),$((5 + 2 * i)) VLLM_TP=2 \
  VLLM_MODEL=unsloth/gpt-oss-20b-BF16 VLLM_ENABLE_R3=1 HF_HOME="$HALO_SCRATCH/hf" \
  VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text \
  VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss \
  VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    docker compose -p "halo-vllm$i" -f docker-compose.vllm.yml up -d vllm-server
done
wait_for http://localhost:8000/health 1800
wait_for http://localhost:8001/health 1800

overrides=("${attention[@]}" --report_to=none)
[ "$mode" = smoke ] && overrides+=(--max_steps=3 --eval_on_start=false --eval_strategy=no --save_steps=1000)

echo "== trainer on GPUs 0-3, log at $log"
in_image --gpus all -e CUDA_VISIBLE_DEVICES=0,1,2,3 -e DIST_NCCL_TIMEOUT_MINUTES=60 --cap-add=SYS_PTRACE \
  "$train_image" torchrun --nproc_per_node=4 competition/minecraft/halo_env/train.py "$run_config" \
  "${overrides[@]}" --output_dir="$HALO_SCRATCH/checkpoints/minecraft-$mode" 2>&1 | tee "$log"
