"""The Minecraft GRPO campaign on Modal: one container, two H200 GPUs.

The campaign image already holds both Python stacks and the game, and its
ENTRYPOINT (`/opt/campaign/run_campaign.sh`) brings the whole run up. This file
puts that image on two GPUs, mounts the two volumes, and runs it.

    modal run competition/minecraft/deploy/modal_train.py --mode smoke

Volumes:
    halo-mc-campaign-scratch  /scratch   checkpoints, logs, dataset, paper jars
    halo-mc-hf-cache          /mnt/hf    the Hugging Face cache, shared with modal_vllm.py

GPU Functions are preemptible on Modal. `run_campaign.sh` saves every 15 steps
(train mode), and `retries` restarts a preempted call from the last start; the
trainer resumes through `resume_from_checkpoint` only when the caller asks for
it, so a retry repeats at most one save interval of work.
"""

import os
import subprocess
from pathlib import Path

import modal

# Paths stay repo-relative: the container re-imports this module as
# /root/modal_train.py, where no repo exists, so any Path() work at module
# level would fail there. Only _campaign_image touches the filesystem.

app = modal.App("halo-mc-campaign")


@app.function(serialized=True)
def _campaign_image() -> modal.Image:
    """The repo's campaign Dockerfile as a Modal image.

    Decorated plain function: the client calls it once, at import, and every
    container receives its result as data. The file walks inside would fail
    there, because Modal re-imports this script inside a container as
    /root/modal_train.py, where the repo does not exist.
    """
    # The launch directory anchors the path: Modal imports the script from a
    # local copy, so __file__ has no repo above it.
    repo = Path(os.getcwd())  # halo-private when launched by modal run
    dockerfile = repo / "competition/minecraft/deploy/containers/campaign.Dockerfile"
    return (
        modal.Image.from_dockerfile(dockerfile, context_dir=repo)
        .pip_install("modal==1.6.2")  # the runner imports this inside the container
        .pip_install("hf" if False else "huggingface_hub")  # the checkpoint upload path
        .entrypoint([])
    )


@app.function(serialized=True)
def _hf_runner_dir() -> str:
    """The repo directory, mounted at /repo as the HF runner expects."""
    return str(Path(os.getcwd()))


# Modal builds it once and caches it by content hash, so later runs skip the build.
image = _campaign_image.local()


scratch = modal.Volume.from_name("halo-mc-campaign-scratch", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("halo-mc-hf-cache", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200:2",
    cpu=32,
    memory=131072,
    volumes={"/scratch": scratch, "/mnt/hf": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("wandb-secret")],
    mounts=[modal.Mount.from_local_dir(_hf_runner_dir.local(), remote_path="/repo")],
    timeout=4 * 60 * 60,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
)
def campaign(mode: str) -> str:
    """Run the campaign script. Returns the log tail plus the exit code.

    The env carries the settings the HF runs proved: a Ray head capped to the
    actor pool (8), W&B entity, and the world count that follows the pool.
    """
    env = {
        **os.environ,
        "RAY_NUM_CPUS": os.environ.get("RAY_NUM_CPUS", "8"),
        "WANDB_ENTITY": "munich-logic-lab",
        "WORLD_COUNT": os.environ.get("RAY_NUM_CPUS", "8"),
        # The checkpoint stays on the Modal volume; there is no bucket to sync to.
        "OUTPUT_ROOT": "/scratch/checkpoints",
    }
    # The HF runner carries every proven fix (Ray cap, PYTHONPATH scoping,
    # shard wait, API upload); the campaign image's own runner predates them.
    runner = "/repo/competition/minecraft/deploy/hf_smoke.sh"
    proc = subprocess.run(
        ["bash", runner, mode],
        capture_output=True,
        text=True,
        timeout=3.5 * 60 * 60,
        env=env,
    )
    lines = (proc.stdout + proc.stderr).splitlines()
    print("\n".join(lines), flush=True)  # the app log keeps the whole run
    return f"exit={proc.returncode}\n" + "\n".join(lines[-120:])


@app.local_entrypoint()
def main(mode: str = "smoke"):
    print(campaign.remote(mode))
