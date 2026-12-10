"""Run the Minecraft GRPO job in one Daytona GPU sandbox, the way deploy/modal_train.py runs it on Modal.

    PY=~/Documents/projects/mc-runs/daytona-env/venv/bin/python   # an environment with daytona[v0-sdk]
    $PY competition/minecraft/deploy/daytona_train.py launch --gpu-type H200 --adapter <adapter dir> \\
        --paper-seed <Paper offline folder> --knob TRAIN_MAX_STEPS=20 --knob WORLD_COUNT=32 ...
    $PY competition/minecraft/deploy/daytona_train.py logs > run.log      # follows the job's log until it ends
    $PY competition/minecraft/deploy/daytona_train.py status
    $PY competition/minecraft/deploy/daytona_train.py stop

`launch` creates the sandbox from Halo's public vLLM image with a volume at /vol, uploads the committed checkout
(git archive HEAD), the Paper folder and the adapter to /upload, and starts deploy/daytona_job.sh in the background.
Each `--knob KEY=VALUE` becomes an environment variable of the job (hf_smoke.sh's GPU_LAYOUT, WORLD_COUNT,
RAY_NUM_CPUS, SIDECARS, TRAIN_ATTN, TRAIN_OVERRIDES, TRAIN_WEIGHTS, TRAIN_MAX_STEPS, ...). The API key comes from
DAYTONA_API_KEY in the environment or in the repository's .env, and is never printed. The sandbox id is kept in
STATE for the other commands.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from daytona import Daytona, DaytonaConfig
from daytona.v0 import CreateSandboxFromImageParams, GpuType, Resources, SessionExecuteRequest, VolumeMount

logger = logging.getLogger(__name__)

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME = "halo-mc-grpo"
SESSION = "grpo"
JOB_LOG = "/scratch/job.log"
REPO = Path(__file__).resolve().parents[3]
STATE = Path.home() / "Documents/projects/mc-runs/daytona-state.json"


def _client():
    if "DAYTONA_API_KEY" not in os.environ:
        env_file = REPO / ".env"
        for line in env_file.read_text().splitlines() if env_file.exists() else []:
            key, _, value = line.partition("=")
            if key.strip().startswith("DAYTONA_"):
                os.environ[key.strip()] = value.strip().strip('"').strip("'")
    if not os.environ.get("DAYTONA_API_KEY"):
        raise SystemExit(f"no DAYTONA_API_KEY in the environment or in {REPO / '.env'}")
    return Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"])).v0


def _sandbox(daytona):
    return daytona.get(json.loads(STATE.read_text())["sandbox_id"])


def _upload_bundle(sandbox, paper_seed: Path, adapter: Path | None) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        repo_tar = Path(scratch) / "repo.tar.gz"
        with repo_tar.open("wb") as out:
            archive = subprocess.Popen(
                ["git", "-C", str(REPO), "archive", "--format=tar", "HEAD"], stdout=subprocess.PIPE
            )
            subprocess.run(["gzip", "-1"], stdin=archive.stdout, stdout=out, check=True)
            if archive.wait() != 0:
                raise SystemExit("git archive failed")
        seed_tar = Path(scratch) / "paper-seed.tar"
        with tarfile.open(seed_tar, "w") as tar:
            tar.add(paper_seed, arcname="paper-seed")
        files = {repo_tar: "/upload/repo.tar.gz", seed_tar: "/upload/paper-seed.tar"}
        files[REPO / "competition/minecraft/deploy/daytona_job.sh"] = "/upload/daytona_job.sh"
        if adapter is not None:
            files.update({path: f"/upload/adapter/{path.name}" for path in adapter.iterdir() if path.is_file()})
        sandbox.process.exec("mkdir -p /upload/adapter", timeout=60)
        for local, remote in files.items():
            logger.warning("uploading %s (%.0f MB)", local.name, local.stat().st_size / 1e6)
            sandbox.fs.upload_file(str(local), remote, timeout=60 * 60)


def launch(args) -> None:
    if STATE.exists():
        raise SystemExit(f"{STATE} names a sandbox already; stop it first")
    knobs = dict(knob.split("=", 1) for knob in args.knob)
    if args.base_model:
        knobs["BASE_MODEL"] = args.base_model
    elif args.adapter is None:
        raise SystemExit("give --adapter (merged into its hub base on the sandbox) or --base-model")
    daytona = _client()
    volume = daytona.volume.get(VOLUME, create=True)
    while volume.state not in ("ready", "READY"):
        time.sleep(5)
        volume = daytona.volume.get(VOLUME)
    params = CreateSandboxFromImageParams(
        image=IMAGE,
        name=args.name,
        resources=Resources(
            cpu=args.cpu, memory=args.memory, disk=args.disk, gpu=args.gpus, gpu_type=GpuType[args.gpu_type]
        ),
        volumes=[VolumeMount(volume_id=volume.id, mount_path="/vol")],
        env_vars=knobs,
        os_user="root",
        auto_stop_interval=0,
        ttl_minutes=int(args.ttl_hours * 60),
        spot=args.spot,
    )
    logger.warning(
        "creating the sandbox (%d x %s, %s)", args.gpus, args.gpu_type, "spot" if args.spot else "on demand"
    )
    sandbox = daytona.create(params, timeout=args.create_timeout)
    STATE.write_text(json.dumps({"sandbox_id": sandbox.id, "offset": 0}))
    logger.warning("sandbox %s is up", sandbox.id)
    _upload_bundle(sandbox, args.paper_seed, None if args.base_model else args.adapter)
    sandbox.process.create_session(SESSION)
    sandbox.process.execute_session_command(
        SESSION, SessionExecuteRequest(command=f"bash /upload/daytona_job.sh > {JOB_LOG} 2>&1", run_async=True)
    )
    logger.warning("job started; follow it with: daytona_train.py logs")


def logs(args) -> None:
    """Print the job log's new bytes every `interval` seconds until the sandbox is gone."""
    daytona = _client()
    state = json.loads(STATE.read_text())
    while True:
        try:
            sandbox = _sandbox(daytona)
            reply = sandbox.process.exec(f"tail -c +{state['offset'] + 1} {JOB_LOG} | head -c 1000000", timeout=120)
        except Exception as error:  # a deleted or evicted sandbox ends the follow
            sys.stdout.write(f"[daytona_train] the sandbox is unreachable: {error}" + "\n")
            return
        chunk = reply.result or ""
        if chunk:
            sys.stdout.write(chunk)
            sys.stdout.flush()
            state["offset"] += len(chunk.encode())
            STATE.write_text(json.dumps(state))
        time.sleep(args.interval)


def status(args) -> None:
    sandbox = _sandbox(_client())
    sys.stdout.write(json.dumps({"id": sandbox.id, "state": str(sandbox.state)}) + "\n")


def stop(args) -> None:
    daytona = _client()
    sandbox = _sandbox(daytona)
    daytona.delete(sandbox)
    STATE.unlink()
    sys.stdout.write(f"deleted {sandbox.id}" + "\n")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("launch")
    start.add_argument("--gpu-type", default="H200", choices=[member.name for member in GpuType])
    start.add_argument("--gpus", type=int, default=2)
    start.add_argument("--cpu", type=int, default=32)
    start.add_argument("--memory", type=int, default=256, help="GiB")
    start.add_argument("--disk", type=int, default=500, help="GiB")
    start.add_argument("--spot", action="store_true", help="preemptible: cheaper, and can end without notice")
    start.add_argument("--ttl-hours", type=float, default=12.0, help="the sandbox is deleted at this deadline")
    start.add_argument("--create-timeout", type=float, default=3600.0)
    start.add_argument("--name", default="halo-mc-grpo")
    start.add_argument("--adapter", type=Path, help="an SFT adapter dir, merged into its hub base on the sandbox")
    start.add_argument("--base-model", help="a hub id or sandbox path to start from instead of --adapter")
    start.add_argument("--paper-seed", type=Path, required=True)
    start.add_argument("--knob", action="append", default=[], metavar="KEY=VALUE")
    start.set_defaults(run=launch)
    follow = commands.add_parser("logs")
    follow.add_argument("--interval", type=float, default=30.0)
    follow.set_defaults(run=logs)
    commands.add_parser("status").set_defaults(run=status)
    commands.add_parser("stop").set_defaults(run=stop)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
