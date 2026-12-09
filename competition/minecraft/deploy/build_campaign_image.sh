#!/usr/bin/env bash
# Builds the campaign image on the local Docker host (desktop), staging the
# build context to avoid shipping .git and unrelated repo files.
#
#   bash build_campaign_image.sh          # build + tag halo-mc-campaign:smoke
#   bash build_campaign_image.sh --push   # also push to cr.hf.co/<HF_USER>/...
set -euo pipefail

repo=${CAMPAIGN_REPO_ROOT:?set CAMPAIGN_REPO_ROOT to the halo-private checkout root}
stage=/tmp/campaign-build
tag=${CAMPAIGN_TAG:-halo-mc-campaign:smoke}

rm -rf "$stage"
mkdir -p "$stage/docker" "$stage/docker/vllm/patches" "$stage/docker/vllm/plugins"
cp "$repo/docker/engine_source_patch.py" "$stage/docker/"
cp "$repo/docker/nccl_pin.py" "$stage/docker/"
cp "$repo/docker/vllm/patches/patch_vllm_source.py" "$stage/docker/vllm/patches/"
cp "$repo/docker/vllm/patches/vllm_topp_split_guard_patch.py" \
   "$repo/docker/vllm/patches/vllm_layerwise_reload_patch.py" \
   "$repo/docker/vllm/patches/vllm_weight_transfer_reinit_patch.py" \
   "$repo/docker/vllm/patches/vllm_reasoning_forced_end_patch.py" \
   "$repo/docker/vllm/patches/vllm_thinking_budget_completion_patch.py" \
   "$repo/docker/vllm/patches/vllm_image_identity_patch.py" \
   "$repo/docker/vllm/patches/sitecustomize.py" "$stage/docker/vllm/patches/"
cp "$repo/docker/vllm/plugins/gpt_oss_text_tool_parser.py" \
   "$repo/docker/vllm/plugins/gpt_oss_reasoning_parser.py" "$stage/docker/vllm/plugins/"
cp "$repo/uv.lock" "$stage/"
cp -r "$repo/jinja-templates" "$stage/jinja-templates"
cp -r "$repo/competition/minecraft" "$stage/competition-minecraft"
mkdir -p "$stage/competition"
mv "$stage/competition-minecraft" "$stage/competition/minecraft"
cp "$repo/competition/minecraft/deploy/containers/campaign.Dockerfile" "$stage/Dockerfile"

cd "$stage"
docker build -f Dockerfile -t "$tag" . "$@"
if [ "${PUSH:-0}" = "1" ]; then
  remote=${CAMPAIGN_REMOTE:?set CAMPAIGN_REMOTE to cr.hf.co/<account>/<repo>}
  docker tag "$tag" "$remote:smoke"
  docker push "$remote:smoke"
fi
docker image inspect "$tag" --format 'built {{.Size}} bytes'
