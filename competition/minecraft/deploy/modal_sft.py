"""The SFT warm start on Modal: Halo's SFT script in the halo:blackwell image, on B200s with FA4.

    ~/.local/bin/modal run competition/minecraft/deploy/modal_sft.py --dataset <local dataset dir> --gpus 2
    ~/.local/bin/modal run competition/minecraft/deploy/modal_sft.py --dataset <dir> --base /vol/checkpoints/<model>
    ~/.local/bin/modal run competition/minecraft/deploy/modal_sft.py --dataset <name> --logs <eval run>,<eval run>
    ~/.local/bin/modal run competition/minecraft/deploy/modal_sft.py --check-only --dataset <local dataset dir>
    ~/.local/bin/modal run competition/minecraft/deploy/modal_sft.py --merge-adapter <adapter dir> --run sft-v2-merged
    ~/.local/bin/modal run competition/minecraft/deploy/modal_sft.py --merge-path /scratch/<run>/checkpoint-N --run grpo

A local dataset directory, written by halo_env/build_sft_dataset.py, is uploaded to the volume `halo-mc-sft` under
datasets/<its name>. With `--logs`, the dataset is built on Modal instead, from those runs' logs on the eval volume
`halo-mc-eval`, and named `--dataset`. The checkpoints land under checkpoints/<run>. `--merge-adapter` uploads a
local adapter folder (a checkpoint's resume_adapter) and merges it into its hub base at checkpoints/<run>, which is how a
model trained in another workspace reaches this one's volume. `--check-only` runs on CPU only: the environment tests
that need Halo, and Halo's completion masking on the dataset's last row, which must train that row's reasoning and
tool call and nothing of its history. `--max-steps` bounds a smoke run. `--base` trains from a merged checkpoint on the
volume, mounted at /vol, instead of the config's hub model. `--overrides` adds trainer flags, each replacing the config's
value of the same key (`--overrides "--max_length=16384"`).
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
REPO = "/workspace"
VOLUME_DIR = "/vol"
EVAL_DIR = "/runs"
CONFIG = "competition/minecraft/halo_env/configs/gptoss-20b-minecraft-sft-warmstart.yaml"
DATASET_PLACEHOLDER = "- <dataset dir written by build_sft_dataset.py>"

# The container re-imports this file as /root/modal_sft.py, where no repository sits above it.
_repo = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
_game = "competition/minecraft"
ENV = {
    "PYTHONPATH": f"{REPO}:{REPO}/{_game}",
    "HF_HOME": f"{VOLUME_DIR}/hf",
    "TMPDIR": "/tmp",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
image = (
    modal.Image.from_registry(IMAGE)
    .add_local_dir(_repo / "halo", f"{REPO}/halo", ignore=["**/__pycache__"])
    .add_local_dir(_repo / "scripts", f"{REPO}/scripts", ignore=["**/__pycache__"])
    .add_local_dir(_repo / "jinja-templates", f"{REPO}/jinja-templates")
    .add_local_dir(
        _repo / _game, f"{REPO}/{_game}", ignore=["**/__pycache__", "mineflayer", "runs", "**/node_modules"]
    )
)
app = modal.App("halo-mc-sft", image=image)
volume = modal.Volume.from_name("halo-mc-sft", create_if_missing=True)
eval_runs = modal.Volume.from_name("halo-mc-eval", create_if_missing=True)


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    logger.warning("$ %s", " ".join(command))
    subprocess.run(command, cwd=REPO, env={**os.environ, **ENV, **(env or {})}, check=True)


@app.function(cpu=4.0, memory=16384, timeout=3600, volumes={VOLUME_DIR: volume, EVAL_DIR: eval_runs})
def build(runs: list[str], dataset: str, keep_last_observations: int) -> None:
    """Build the dataset `dataset` from the logs of the eval runs `runs`, beside the logs, without a download."""
    logs = [f"{EVAL_DIR}/{run}/logs" for run in runs]
    out = f"{VOLUME_DIR}/datasets/{dataset}"
    keep = str(keep_last_observations)
    _run(
        [
            sys.executable,
            f"{_game}/halo_env/build_sft_dataset.py",
            "--logs",
            *logs,
            "--out",
            out,
            "--keep-last-observations",
            keep,
        ]
    )
    volume.commit()


@app.function(cpu=4.0, memory=16384, timeout=1800, volumes={VOLUME_DIR: volume})
def check(dataset: str) -> None:
    """The Halo-side tests and the masking check, on CPU."""
    tests = ["-k", "MinecraftEnvironmentTests", "-k", "DatasetTests"]  # the environment and both dataset builders
    _run(
        [sys.executable, "-m", "unittest", "discover", "-s", f"{_game}/tests", "-p", "test_halo_env.py", *tests, "-v"]
    )
    _run([sys.executable, f"{_game}/deploy/sft_row_check.py", f"{VOLUME_DIR}/datasets/{dataset}/train.jsonl"])
    volume.commit()


# A GRPO run reads its base at /models (deploy/modal_train.py) and writes to its scratch volume, so its adapters name
# that base path; the merge mounts both volumes where the run had them.
MODELS_DIR = "/models"
campaign = modal.Volume.from_name("halo-mc-campaign-scratch", create_if_missing=True, version=2)


@app.function(
    cpu=8.0,
    memory=65536,
    timeout=2 * 3600,
    volumes={MODELS_DIR: volume, "/scratch": campaign},
)
def merge(adapter_dir: str, run: str) -> None:
    """Merge the adapter at `adapter_dir` (a path in this container) into its base, as a full model at checkpoints/<run>
    on this app's volume, where the eval serves it from."""
    script = "scripts/after_training/merge_peft_adapters.py"
    output = f"{MODELS_DIR}/checkpoints/{run}"
    command = [sys.executable, script, "--adapter_dir", adapter_dir, "--output_dir", output, "--streaming"]
    _run(command, env={"HF_HOME": f"{MODELS_DIR}/hf"})
    volume.commit()


def _train(dataset: str, run: str, gpus: int, max_steps: int, base: str, extra: list[str]) -> None:
    # Halo reads a local folder only as a save_to_disk DatasetDict, which keeps the held-out split as `test`.
    source = f"{VOLUME_DIR}/datasets/{dataset}"
    saved = f"/tmp/datasets/{dataset}"
    splits = {split: f"{source}/{split}.jsonl" for split in ("train", "test")}
    _run(
        [
            sys.executable,
            "-c",
            f"import datasets; datasets.load_dataset('json', data_files={splits!r}).save_to_disk({saved!r})",
        ]
    )
    # `dataset` is a list field, which Halo takes only from the YAML, so the run gets its own copy of the config.
    config = Path("/tmp/sft-run.yaml")
    text = (Path(REPO) / CONFIG).read_text()
    config.write_text(text.replace(DATASET_PLACEHOLDER, f"- {saved}"))
    overrides = [
        f"--output_dir={VOLUME_DIR}/checkpoints/{run}",
        *([f"--model_name_or_path={base}"] if base else []),
        *([f"--max_steps={max_steps}", f"--save_steps={max_steps}", f"--eval_steps={max_steps}"] if max_steps else []),
        *extra,
    ]
    try:
        _run(["torchrun", f"--nproc_per_node={gpus}", "scripts/training/sft.py", str(config), *overrides])
    finally:
        volume.commit()


@app.function(gpu="B200:1", cpu=16.0, memory=131072, timeout=12 * 3600, volumes={VOLUME_DIR: volume})
def train_1(dataset: str, run: str, max_steps: int, base: str, extra: list[str]) -> None:
    _train(dataset, run, 1, max_steps, base, extra)


@app.function(gpu="B200:2", cpu=32.0, memory=262144, timeout=12 * 3600, volumes={VOLUME_DIR: volume})
def train_2(dataset: str, run: str, max_steps: int, base: str, extra: list[str]) -> None:
    _train(dataset, run, 2, max_steps, base, extra)


@app.local_entrypoint()
def main(
    dataset: str = "",
    run: str = "sft-warmstart",
    gpus: int = 2,
    max_steps: int = 0,
    check_only: bool = False,
    logs: str = "",
    keep_last_observations: int = 3,
    merge_adapter: str = "",
    merge_path: str = "",
    base: str = "",
    overrides: str = "",
) -> None:
    """`keep_last_observations` must equal the GRPO config's environment_kwargs value. `merge_path` merges an adapter
    already on a volume, as /models/... (this app's volume) or /scratch/... (the GRPO runner's)."""
    if merge_adapter:
        with volume.batch_upload(force=True) as batch:
            batch.put_directory(merge_adapter, f"adapters/{run}")
        merge.remote(f"{MODELS_DIR}/adapters/{run}", run)
        return
    if merge_path:
        merge.remote(merge_path, run)
        return
    if not dataset:
        raise SystemExit("give --dataset, or --merge-adapter with --run")
    if logs:
        name = dataset
        build.remote(logs.split(","), name, keep_last_observations)
    else:
        local = Path(dataset)
        name = local.name
        with volume.batch_upload(force=True) as batch:
            for split in ("train.jsonl", "test.jsonl"):
                batch.put_file(local / split, f"datasets/{name}/{split}")
    if check_only:
        check.remote(name)
        return
    {1: train_1, 2: train_2}[gpus].remote(name, run, max_steps, base, overrides.split())
