"""The Minecraft GRPO campaign on Modal: the HF-proven environment, one container.

The runner is the same hf_smoke.sh that went green three times on HF Jobs and once
on Modal: the patched Halo vLLM image IS the server (no merged stacks, no ABI
clash), the trainer env is built in-job by `uv sync --frozen`, and the game stack
installs its JVM and Node in-job. This file only puts that environment on Modal.

    modal run --detach competition/minecraft/deploy/modal_train.py --mode train

The local entrypoint reads the caller's environment (GAME_BACKEND, WORLD_COUNT,
RAY_NUM_CPUS, TRAIN_MAX_STEPS, TEST_MAX_STEPS, RESUME_FROM, BASE_MODEL, TRAIN_WEIGHTS,
TRAIN_ROWS, TRAIN_ATTN, TRAIN_OVERRIDES, MAX_TRAIN_ROW_TOKENS, SIDECARS) and passes the values
as function arguments: a Modal function's container never inherits the local shell.
Four more set the container itself: GPU (default H200:2; B200:2 with TRAIN_ATTN=fa4), TIMEOUT_HOURS (default 9,
the hard stop that also caps the bill),
MODAL_SECRETS (comma-separated, default huggingface-secret,wandb-secret; empty for
none) and MODEL_VOLUME, a volume mounted at /models so BASE_MODEL can name a
checkpoint on it, such as the SFT warm start's.

Checkpoints stay on the Modal volume `halo-mc-campaign-scratch`; W&B telemetry goes
through the `wandb-secret`.
"""

import os
import subprocess
from pathlib import Path

import modal

# Paths stay launch-directory-relative: the container re-imports this module as
# /root/modal_train.py, where no repo exists, so no Path() work runs at module
# level.
app = modal.App("halo-mc-campaign")


def _image() -> modal.Image:
    """The patched Halo vLLM image plus the repo, as the HF runner expects it.

    The merged campaign image (two torch stacks in one root) dies in vLLM's
    engine-core child with a flash-attn ABI clash, so the server runs in its
    own image here and the trainer env is built in-job, exactly as on HF.
    """
    repo = Path(os.getcwd())  # halo-private when launched by modal run
    return (
        # add_python gives Modal's own runner an interpreter it can detect; the image's
        # patched python still serves vLLM (that morning probe pattern worked).
        modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
        # The image has no bare python or pip; the container's client must match the launching one.
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .add_local_dir(str(repo), remote_path="/repo", copy=True,
                       ignore=[".git", ".venv", "**/__pycache__", "**/node_modules"])
        .entrypoint([])
    )


image = _image()

scratch = modal.Volume.from_name("halo-mc-campaign-scratch", create_if_missing=True, version=2)
SECRETS = "huggingface-secret,wandb-secret"
KNOBS = (
    "GAME_BACKEND",
    "WORLD_COUNT",
    "RAY_NUM_CPUS",
    "TRAIN_MAX_STEPS",
    "TEST_MAX_STEPS",
    "RESUME_FROM",
    "BASE_MODEL",
    "TRAIN_WEIGHTS",
    "TRAIN_ROWS",
    "TRAIN_ATTN",
    "TRAIN_OVERRIDES",
    "MAX_TRAIN_ROW_TOKENS",
    "SIDECARS",
)


@app.function(
    image=image,
    gpu="H200:2",
    cpu=64,  # the documented ceiling; 64 actors need it beside vLLM and the trainer
    memory=245760,
    volumes={"/scratch": scratch},  # the GPU, the secrets and a model volume are set per launch (main)
    timeout=9 * 60 * 60,  # the run window; billing stops when the function returns
    retries=modal.Retries(max_retries=0),  # a failed run must not re-bill
)
def campaign(mode: str, knobs: dict[str, str] | None = None) -> str:
    """Run the HF runner. Returns the log tail plus the exit code.

    ``knobs`` carries the caller's environment settings: the container never
    inherits the local shell, so the local entrypoint reads the values and
    passes them here. The Ray head is Halo's in-process init (the host's CPU
    count is real); RAY_NUM_CPUS sizes the actor pool and the world count.
    """
    knobs = knobs or {}
    env = {
        **os.environ,
        "RAY_NUM_CPUS": knobs.get("RAY_NUM_CPUS", "64"),
        "TEST_MAX_STEPS": knobs.get("TEST_MAX_STEPS", "3"),
        "TRAIN_MAX_STEPS": knobs.get("TRAIN_MAX_STEPS", "30"),
        "WANDB_ENTITY": "munich-logic-lab",
        "WORLD_COUNT": knobs.get("WORLD_COUNT", "64"),
        "GAME_BACKEND": knobs.get("GAME_BACKEND", ""),
        "RESUME_FROM": knobs.get("RESUME_FROM", ""),
        "BASE_MODEL": knobs.get("BASE_MODEL", ""),
        "TRAIN_WEIGHTS": knobs.get("TRAIN_WEIGHTS", ""),
        "TRAIN_ROWS": knobs.get("TRAIN_ROWS", ""),
        "TRAIN_ATTN": knobs.get("TRAIN_ATTN", ""),
        "TRAIN_OVERRIDES": knobs.get("TRAIN_OVERRIDES", ""),
        "MAX_TRAIN_ROW_TOKENS": knobs.get("MAX_TRAIN_ROW_TOKENS", ""),
        "SIDECARS": knobs.get("SIDECARS", "1"),
        # The checkpoint stays on the Modal volume; there is no bucket to sync to.
        "OUTPUT_ROOT": "/scratch/checkpoints",
        # Ray's sockets and GCS storage must sit on LOCAL disk: the volume is a
        # network filesystem, and AF_UNIX + GCS registration over it time out.
        "TMPDIR": "/tmp",
        "RAY_TMPDIR": "/tmp",
    }
    # Stream the runner line by line: Modal shows stdout live on the dashboard,
    # and a captured-then-printed blob is invisible until the function returns.
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        ["bash", "/repo/competition/minecraft/deploy/hf_smoke.sh", mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:  # tee: live on the dashboard, kept for the return
        print(line, end="", flush=True)
        lines.append(line)
    return_code = proc.wait(timeout=300)
    scratch.commit()  # the volume keeps the logs and checkpoints after exit
    return f"exit={return_code}\n" + "\n".join(lines[-120:])


@app.local_entrypoint()
def main(mode: str = "test"):
    # The local shell carries the knobs; the container never sees them, so they
    # ride as arguments. An unset knob passes nothing, so the function defaults
    # apply: an empty string would override them and fall through to the
    # runner's own 16.
    knobs = {name: value for name in KNOBS if (value := os.environ.get(name))}
    secrets = [modal.Secret.from_name(name) for name in os.environ.get("MODAL_SECRETS", SECRETS).split(",") if name]
    volumes = {"/scratch": scratch}
    if model_volume := os.environ.get("MODEL_VOLUME"):
        volumes["/models"] = modal.Volume.from_name(model_volume)
    gpu = os.environ.get("GPU", "H200:2")
    timeout = int(float(os.environ.get("TIMEOUT_HOURS", "9")) * 3600)
    print(campaign.with_options(gpu=gpu, secrets=secrets, volumes=volumes, timeout=timeout).remote(mode, knobs))
