#!/usr/bin/env bash
# The GRPO job inside one Daytona GPU sandbox, started by deploy/daytona_train.py.
#
#   bash /upload/daytona_job.sh
#
# The launcher uploads to /upload: repo.tar.gz (the checkout), paper-seed.tar (Paper's offline folder, see
# PAPER_SEED in mineflayer/start_stack.sh) and, unless BASE_MODEL names a model already, adapter/ (an SFT LoRA
# adapter whose adapter_config.json names its hub base). The adapter is merged into that base, which becomes
# BASE_MODEL for the server and the trainer, and hf_smoke.sh runs the train mode with the caller's knobs. A GPU
# sandbox is deleted when it stops, so each checkpoint's adapter and trainer state are copied to the volume at
# /vol as soon as they are written.
set -euo pipefail

log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

export SCRATCH=/scratch OUTPUT_ROOT=/scratch/checkpoints
mkdir -p /repo /scratch "$OUTPUT_ROOT" /vol/checkpoints
log "unpacking the checkout and Paper's offline folder"
tar -xzf /upload/repo.tar.gz -C /repo
tar -xf /upload/paper-seed.tar -C /scratch
export PAPER_SEED=/scratch/paper-seed

# The same locked trainer environment hf_smoke.sh builds (its own sync then finds nothing to do), here first so the
# merge can use it before the server needs BASE_MODEL.
export UV_PROJECT_ENVIRONMENT=/opt/trainervenv HF_HOME=/scratch/hf
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
(cd /repo && uv sync --frozen --no-dev --no-install-package causal-conv1d)

if [ -z "${BASE_MODEL:-}" ]; then
  log "merging the uploaded adapter into its hub base"
  (cd /repo && /opt/trainervenv/bin/python scripts/after_training/merge_peft_adapters.py \
     --adapter_dir /upload/adapter --output_dir /scratch/base-merged --streaming)
  export BASE_MODEL=/scratch/base-merged
fi
log "base model: $BASE_MODEL"

# Copy each finished checkpoint's adapter and state to the volume; trainer_state.json is written last.
(
  while true; do
    for done_marker in "$OUTPUT_ROOT"/*/checkpoint-*/trainer_state.json; do
      [ -e "$done_marker" ] || continue
      checkpoint=$(dirname "$done_marker")
      target=/vol/checkpoints/$(basename "$(dirname "$checkpoint")")/$(basename "$checkpoint")
      [ -e "$target/trainer_state.json" ] && continue
      mkdir -p "$target"
      cp -r "$checkpoint"/resume_adapter "$checkpoint"/*.json "$target"/ 2>/dev/null || true
      cp "$done_marker" "$target"/ && log "copied $(basename "$checkpoint") to the volume"
    done
    sleep 60
  done
) &

bash /repo/competition/minecraft/deploy/hf_smoke.sh train
