#!/usr/bin/env bash
# Serve GPT-OSS-20B on a single rented GPU (1x H100 / H200 / B200) with Halo's patched vLLM image.
#
#   HALO_SCRATCH=/path/on/large/volume bash competition/minecraft/deploy/serve_single_gpu.sh
#
# Optional env vars:
#   VLLM_MODEL=unsloth/gpt-oss-20b-BF16   (or openai/gpt-oss-20b)
#   VLLM_MODEL=$HALO_SCRATCH/checkpoints/minecraft-train/checkpoint-45  (merged training checkpoint)
#   VLLM_SERVED_NAME=policy               (the name clients ask for; default: the model)
#   VLLM_PORT=8000
#   VLLM_CUDA_DEVICES=0
#   VLLM_LORA_MODULE=mc-lora=/path/to/adapter
#   VLLM_MAX_LORA_RANK=64
# Optional env vars:
#   DOCKER_GPU_FLAG: GPU docker flag. Set "--device nvidia.com/gpu=all" on a CDI host (for example NixOS).
# The image entrypoint is `vllm serve`, so this script clears it with --entrypoint "" (Modal does the same).
set -euo pipefail

: "${HALO_SCRATCH:?set HALO_SCRATCH to a directory on a large volume (check with df -h)}"
cd "$(git rev-parse --show-toplevel)"

vllm_image=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
model=${VLLM_MODEL:-unsloth/gpt-oss-20b-BF16}
served_name=${VLLM_SERVED_NAME:-$model}
port=${VLLM_PORT:-8000}
gpu_id=${VLLM_CUDA_DEVICES:-0}
container=${VLLM_CONTAINER_NAME:-halo-mc-vllm}
lora_module=${VLLM_LORA_MODULE:-}
max_lora_rank=${VLLM_MAX_LORA_RANK:-64}

# A local model path must sit under HALO_SCRATCH, which this script mounts into the container.
if [[ "$model" == /* && ! -e "$model" ]]; then
  echo "VLLM_MODEL points at a missing local path: $model" >&2
  exit 1
fi

if [ -n "${DOCKER_GPU_FLAG:-}" ]; then
  # Word splitting is intended: the variable holds flag pairs like "--device nvidia.com/gpu=all".
  gpu_flags=(${DOCKER_GPU_FLAG})
else
  gpu_flags=(--gpus all)
fi

mkdir -p "$HALO_SCRATCH/hf"
docker rm -f "$container" >/dev/null 2>&1 || true

lora_args=()
if [ -n "$lora_module" ]; then
  lora_args=(--enable-lora --max-lora-rank "$max_lora_rank" --lora-modules "$lora_module")
fi

docker run -d --rm --name "$container" "${gpu_flags[@]}" \
  --entrypoint "" \
  --ipc=host --network host \
  -e CUDA_VISIBLE_DEVICES="$gpu_id" \
  -e VLLM_SERVER_DEV_MODE=0 \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -v "$HALO_SCRATCH/hf:/root/.cache/huggingface" \
  -v "$PWD/jinja-templates:/jinja-templates:ro" \
  -v "$HALO_SCRATCH:$HALO_SCRATCH" \
  "$vllm_image" \
  vllm serve "$model" \
    --served-model-name "$served_name" \
    --host 0.0.0.0 \
    --port "$port" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --dtype auto \
    --moe-backend triton \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
    --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
    --reasoning-parser openai_gptoss \
    --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    "${lora_args[@]}"

echo "waiting for http://127.0.0.1:$port/health ..."
deadline=$((SECONDS + 1200))
until curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
  [ "$SECONDS" -lt "$deadline" ] || { echo "vLLM did not become healthy in 1200s; check: docker logs $container" >&2; exit 1; }
  sleep 5
done
echo "vLLM ready at http://127.0.0.1:$port/v1 (model=$model)"
