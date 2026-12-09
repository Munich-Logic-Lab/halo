# syntax=docker/dockerfile:1.7
# Campaign image for the Minecraft GRPO run on HF Jobs: ONE container that holds
# the Halo trainer (base image, untouched), Halo's patched vLLM server env (copied
# from the official server image into /opt/server-env), and the game stack
# (Java 21 + Paper, Node 20 + Mineflayer, the mcgame service).
#
# Build from the repo root:
#   docker build -f competition/minecraft/deploy/containers/campaign.Dockerfile \
#     -t halo-mc-campaign:smoke .
#
# Inside the container, run_campaign.sh picks an environment per process:
#   trainer  -> base env   (torch 2.11 + FA3 + halo, CUDA device 0)
#   vllm     -> server env (torch 2.13 + vllm 0.32.0 + halo patches, CUDA device 1)
# NCCL is pinned to the same wheel on both sides (uv.lock), which is the only
# cross-process ABI the weight sync needs. Torch versions differ by design; the
# shipped images differ the same way.

# ── Stage 1: the official patched server env ────────────────────────────────
# Replicates Dockerfile.vllm's release path exactly (same asserts, same files),
# so the copied env behaves like halo:vllm-0.32.0-1.3.0.
FROM vllm/vllm-openai:v0.32.0 AS server-env

COPY docker/engine_source_patch.py docker/vllm/patches/patch_vllm_source.py /opt/halo/
RUN python3 /opt/halo/patch_vllm_source.py

COPY docker/vllm/patches/vllm_topp_split_guard_patch.py /opt/vllm_patches/
ENV VLLM_USE_V2_MODEL_RUNNER=1

COPY docker/vllm/plugins/gpt_oss_text_tool_parser.py /opt/gpt_oss_text_tool_parser.py
COPY docker/vllm/plugins/gpt_oss_reasoning_parser.py /opt/gpt_oss_reasoning_parser.py

COPY uv.lock docker/nccl_pin.py /tmp/
RUN NCCL_V=$(python3 /tmp/nccl_pin.py /tmp/uv.lock) \
    && pip install --no-cache-dir "nvidia-nccl-cu13==${NCCL_V}" --no-deps

COPY docker/vllm/patches/vllm_layerwise_reload_patch.py \
     docker/vllm/patches/vllm_weight_transfer_reinit_patch.py \
     docker/vllm/patches/vllm_reasoning_forced_end_patch.py \
     docker/vllm/patches/vllm_thinking_budget_completion_patch.py \
     docker/vllm/patches/vllm_image_identity_patch.py \
     docker/vllm/patches/sitecustomize.py /opt/vllm_patches/

# ── Stage 2: the Halo trainer base ──────────────────────────────────────────
FROM public.ecr.aws/whitecircle/halo:hopper AS base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless nodejs npm curl jq \
    && rm -rf /var/lib/apt/lists/*

# The patched server env, isolated under /opt/server-env. The launcher prepends
# it to PYTHONPATH only for the vLLM process, so the trainer never sees it.
# vllm/vllm-openai keeps its packages in the system sitepackages, so the whole
# /usr/local tree comes over: the runner needs /opt/server-env/bin/python, and
# /opt/server-env/dist-packages names the same site-packages.
COPY --from=server-env /usr/local /opt/server-env
# The vllm image keeps its packages under /usr/local but runs the SYSTEM
# /usr/bin/python3, so the launcher's python is a symlink to it and the copied
# packages sit on the path the runner already exports.
# The build check mirrors the runner: the copied packages ride PYTHONPATH, since
# the base image's own interpreter does not look under /opt/server-env.
RUN ln -sfn /usr/bin/python3 /opt/server-env/bin/python \
    && ln -sfn /usr/bin/python3 /opt/server-env/bin/python3 \
    && ln -sfn /opt/server-env/lib/python3.12/dist-packages /opt/server-env/dist-packages \
    && PYTHONPATH=/opt/server-env/lib/python3.12/dist-packages /opt/server-env/bin/python -c 'import vllm; print(vllm.__version__)'
COPY --from=server-env /opt/gpt_oss_text_tool_parser.py /opt/
COPY --from=server-env /opt/gpt_oss_reasoning_parser.py /opt/
COPY --from=server-env /opt/vllm_patches /opt/vllm_patches

# Campaign payload: the competition folder, the chat templates, the runner.
COPY competition/minecraft /opt/campaign/minecraft
COPY jinja-templates /opt/campaign/jinja-templates
COPY competition/minecraft/deploy/campaign_runner.sh /opt/campaign/run_campaign.sh
RUN chmod +x /opt/campaign/run_campaign.sh \
    && cd /opt/campaign/minecraft/mineflayer && npm ci --omit=dev

ENV CAMPAIGN_ROOT=/opt/campaign
WORKDIR /opt/campaign
ENTRYPOINT ["/opt/campaign/run_campaign.sh"]
