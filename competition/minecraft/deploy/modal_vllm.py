"""Deploy a single-GPU GPT-OSS-20B vLLM server on Modal using Halo's patched vLLM image.

Prerequisites (run once):
    uv tool install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...

Launch for a live demo (auto-scales down after 5 min idle):
    modal serve competition/minecraft/deploy/modal_vllm.py

Or deploy persistently:
    modal deploy competition/minecraft/deploy/modal_vllm.py

Optional env overrides at deploy/serve time:
    MC_VLLM_GPU=H200                         # H100 | H200 | B200
    MC_VLLM_MODEL=unsloth/gpt-oss-20b-BF16   # or openai/gpt-oss-20b
    MC_VLLM_MODEL=/mnt/halo/checkpoints/minecraft-train/checkpoint-45  # merged checkpoint inside the volume
    MC_VLLM_LORA_MODULE=mc-lora=/mnt/halo/adapters/checkpoint-100
    MC_VLLM_MAX_LORA_RANK=64
    MC_VLLM_SCALEDOWN_SECONDS=300
"""

import os
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3]
CHAT_TEMPLATE_LOCAL = REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
CHAT_TEMPLATE_REMOTE = "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"

GPU_TYPE = os.environ.get("MC_VLLM_GPU", "H200")
MODEL_ID = os.environ.get("MC_VLLM_MODEL", "unsloth/gpt-oss-20b-BF16")
LORA_MODULE = os.environ.get("MC_VLLM_LORA_MODULE", "")
MAX_LORA_RANK = os.environ.get("MC_VLLM_MAX_LORA_RANK", "64")
SCALEDOWN_SECONDS = int(os.environ.get("MC_VLLM_SCALEDOWN_SECONDS", "300"))

app = modal.App("halo-mc-gpt-oss-20b")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            # Keep Halo's PYTHONPATH so sitecustomize loads Halo's vLLM patches; disable dev routes on public HTTP.
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/mnt/halo/hf",
        }
    )
    .add_local_file(str(CHAT_TEMPLATE_LOCAL), CHAT_TEMPLATE_REMOTE)
)

hf_volume = modal.Volume.from_name("halo-mc-hf-cache", create_if_missing=True, version=2)


@app.function(
    image=vllm_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": hf_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=3600,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=1200)
def serve() -> None:
    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.90",
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        CHAT_TEMPLATE_REMOTE,
    ]
    if LORA_MODULE:
        cmd.extend(["--enable-lora", "--max-lora-rank", MAX_LORA_RANK, "--lora-modules", LORA_MODULE])
    subprocess.Popen(cmd)
