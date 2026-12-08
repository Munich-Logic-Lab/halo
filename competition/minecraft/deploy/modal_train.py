"""The Minecraft GRPO campaign on Modal: the HF-proven environment, one container.

The runner is the same hf_smoke.sh that went green three times on HF Jobs: the
patched Halo vLLM image IS the server (no merged stacks, no ABI clash), the
trainer env is built in-job by `uv sync --frozen`, and the game stack installs
its JVM and Node in-job. This file only puts that environment on Modal.

    modal run competition/minecraft/deploy/modal_train.py --mode test

Checkpoints stay on the Modal volume `halo-mc-campaign-scratch` (there is no HF
bucket to sync to); W&B telemetry goes through the `wandb-secret`.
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
        .run_commands("python3 -m pip install --no-cache-dir 'modal==1.6.2'")  # the image has no bare python/pip
        .add_local_dir(str(repo), remote_path="/repo", copy=True,
                       ignore=[".git", ".venv", "**/__pycache__", "node_modules"])
        .entrypoint([])
    )


image = _image()

scratch = modal.Volume.from_name("halo-mc-campaign-scratch", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200:2",
    cpu=64,  # the documented ceiling; 64 actors need it beside vLLM and the trainer
    memory=245760,
    volumes={"/scratch": scratch},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("wandb-secret")],
    timeout=9 * 60 * 60,  # the run window; billing stops when the function returns
    retries=modal.Retries(max_retries=0),  # a failed run must not re-bill
)
def campaign(mode: str) -> str:
    """Run the HF runner. Returns the log tail plus the exit code.

    The env carries the settings the HF runs proved: a Ray head capped to the
    actor pool (8), the W&B entity, and the world count that follows the pool.
    """
    env = {
        **os.environ,
        # No RAY_ADDRESS/CLI head: the host's CPU count is real here, so Halo's
        # in-process init is the head. RAY_NUM_CPUS sizes the actor pool and the
        # world count; 64 fills every collection slot while the round stays 24.
        "RAY_NUM_CPUS": os.environ.get("RAY_NUM_CPUS", "64"),
        # The test mode's step cap: without it the trainer runs the config's
        # full 300 steps, which the function timeout kills mid-flight.
        "TEST_MAX_STEPS": os.environ.get("TEST_MAX_STEPS", "3"),
        "WANDB_ENTITY": "munich-logic-lab",
        # The world count follows the actor pool: one actor holds one bot in one
        # world, and the sidecar refuses a reset when every world is full.
        "WORLD_COUNT": os.environ.get("WORLD_COUNT", "64"),
        # The real run's step count, set from the pace the probes verified: at
        # ~30 steps the 9 h window closes with the save done.
        "TRAIN_MAX_STEPS": os.environ.get("TRAIN_MAX_STEPS", "30"),
        # The backend the runner plays: stack-only defaults to fake, so a real
        # 64-world probe passes mineflayer here explicitly.
        "GAME_BACKEND": os.environ.get("GAME_BACKEND", ""),
        # Resumes an earlier run by its RUN_SUFFIX after a kill.
        "RESUME_FROM": os.environ.get("RESUME_FROM", ""),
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
    print(campaign.remote(mode))
