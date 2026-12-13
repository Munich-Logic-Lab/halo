"""Run the eval on Modal: Minecraft on CPU containers in parallel, the model behind any OpenAI-compatible API.

    ~/.local/bin/modal run competition/minecraft/deploy/modal_eval.py --run gpt-oss-20b-baseline \\
        --model openai/gpt-oss-20b --seeds 4 --repeats 3 --shards 8

Each container holds one Paper 1.21.4 world, the Mineflayer sidecar, the game service and the recorder, and plays its
share of the episodes one after another, each on a freshly generated world, so every start of a seed is the same
untouched terrain. Logs, SFT rows and videos land on the Modal volume `halo-mc-eval` under <run>/; the local entry
point writes <out>/<run>/summary.json, then fetch the rest with `modal volume get halo-mc-eval <run> <dir>`.
The model key comes from the Modal secret `openrouter` (OPENROUTER_API_KEY). Running the server accepts the
Minecraft EULA (https://aka.ms/MinecraftEULA), which the person launching this does.

`--serve <model>` plays against our own server instead: Halo's patched vLLM, launched as the GRPO runner launches it,
on one H100 for the length of the run, serving a hub id or a checkpoint path on the volume `halo-mc-sft` (mounted at
/models), with the reasoning effort as a top-level field and the `<|call|>` stop, as Halo's rollouts send them.
"""

import contextlib
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

PAPER_URL = (
    "https://fill-data.papermc.io/v1/objects/5ee4f542f628a14c644410b08c94ea42e772ef4d29fe92973636b6813d4eaffc/"
    "paper-1.21.4-232.jar"
)
PAPER_SHA256 = "5ee4f542f628a14c644410b08c94ea42e772ef4d29fe92973636b6813d4eaffc"
NODE_VERSION = "22.12.0"
APP_DIR = "/app"
RUNS_DIR = "/runs"
SERVER_DIR = Path("/srv/mc")
GAME_PORT = 8766
SIDECAR_PORT = 8780
SERVER_START_S = 240  # a fresh world generates its spawn area before the server answers
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_START_S = 1800  # a first start downloads the 41 GB checkpoint
SERVED_MODEL = "policy"
MODELS_DIR = "/models"
TEMPLATE = "/templates/gpt-oss-harmony.jinja"

_local = Path(__file__).resolve().parent.parent  # competition/minecraft

image = (
    modal.Image.from_registry("eclipse-temurin:21-jre-jammy", add_python="3.12")
    .apt_install("curl", "xz-utils")
    .run_commands(
        f"curl -fsSL https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-linux-x64.tar.xz | tar -xJ -C /opt",
        f"ln -s /opt/node-v{NODE_VERSION}-linux-x64/bin/node /opt/node-v{NODE_VERSION}-linux-x64/bin/npm /usr/local/bin/",
        f"mkdir -p /opt/paper && curl -fsSL -o /opt/paper/paper.jar {PAPER_URL}",
        f"echo '{PAPER_SHA256}  /opt/paper/paper.jar' | sha256sum -c -",
    )
    .pip_install("playwright==1.49.1", "imageio-ffmpeg==0.5.1")
    .run_commands("playwright install --with-deps chromium")
    .add_local_dir(_local / "mineflayer", f"{APP_DIR}/mineflayer", copy=True, ignore=["node_modules", ".env"])
    .run_commands(f"cd {APP_DIR}/mineflayer && npm ci --omit=dev")
    .add_local_dir(_local / "mcgame", f"{APP_DIR}/mcgame", ignore=["**/__pycache__"])
    .add_local_dir(_local / "agent", f"{APP_DIR}/agent", ignore=["**/__pycache__"])
    .add_local_dir(_local / "halo_env", f"{APP_DIR}/halo_env", ignore=["**/__pycache__"])
)

vllm_image = (
    # add_python gives Modal's runner an interpreter it can detect, and the pip install its dependencies, as the GRPO
    # runner's image does; vLLM still runs on the image's own patched interpreter.
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "HF_HOME": f"{MODELS_DIR}/hf"})
    .add_local_file(_local.parent.parent / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", TEMPLATE)
)

app = modal.App("halo-mc-eval", image=image)
volume = modal.Volume.from_name("halo-mc-eval", create_if_missing=True)
models = modal.Volume.from_name("halo-mc-sft", create_if_missing=True)


def _server_properties(rcon_password: str) -> str:
    return "\n".join(
        [
            "online-mode=false",
            "allow-flight=true",  # the paused player hangs where the action left it; Paper would kick it as flying
            "enable-rcon=true",
            "rcon.port=25575",
            f"rcon.password={rcon_password}",
            "level-seed=halo",
            "difficulty=normal",
            "view-distance=6",
            "simulation-distance=6",
            "spawn-protection=0",
            "max-players=8",
            "pause-when-empty-seconds=0",
            "",
        ]
    )


def _wait_for(url: str, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"{url} did not answer within {seconds:.0f} s")


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2):
            return True
    except OSError:
        return False


def _accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def _start_world(rcon_password: str, log) -> subprocess.Popen:
    """A fresh world: the old one is deleted, the server started and waited for until it accepts RCON."""
    for name in ("world", "world_nether", "world_the_end"):
        shutil.rmtree(SERVER_DIR / name, ignore_errors=True)
    # The last server's log already says "Done", which would read as this one being ready before it listens.
    latest = SERVER_DIR / "logs" / "latest.log"
    latest.unlink(missing_ok=True)
    server = subprocess.Popen(
        ["java", "-Xms2G", "-Xmx3G", "-jar", "/opt/paper/paper.jar", "--nogui"],
        cwd=SERVER_DIR, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    deadline = time.monotonic() + SERVER_START_S
    while time.monotonic() < deadline:
        if latest.exists() and "Done (" in latest.read_text() and _accepts(25565) and _accepts(25575):
            return server
        if server.poll() is not None:
            raise RuntimeError("the Minecraft server exited while starting; see its log")
        time.sleep(1)
    raise TimeoutError(f"the Minecraft server did not finish starting within {SERVER_START_S} s")


def _stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()


@app.function(image=vllm_image, gpu="H100", cpu=8.0, memory=65536, timeout=10 * 3600, volumes={MODELS_DIR: models})
def serve_model(model: str, handoff: str) -> None:
    """Serve `model` with Halo's patched vLLM, flagged as the GRPO runner flags it, publish the tunnel URL under "url"
    in the Dict `handoff`, and serve until that Dict holds "done". Raises when the server dies or never answers."""
    board = modal.Dict.from_name(handoff)
    models.reload()  # a checkpoint committed after this container started is otherwise invisible
    server = subprocess.Popen(
        ["vllm", "serve", model, "--served-model-name", SERVED_MODEL, "--host", "0.0.0.0", "--port", "8000",
         "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.90", "--dtype", "auto",
         "--moe-backend", "triton", "--enable-prefix-caching", "--enable-auto-tool-choice",
         "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py", "--tool-call-parser", "gpt_oss_text",
         "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
         "--chat-template", TEMPLATE],
        stdin=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        deadline = time.monotonic() + VLLM_START_S
        while not _answers("http://127.0.0.1:8000/health"):
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with {server.returncode} while starting {model}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"vLLM did not answer within {VLLM_START_S} s")
            time.sleep(5)
        with modal.forward(8000) as tunnel:
            board["url"] = tunnel.url
            while not board.get("done", False):
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited with {server.returncode} while serving")
                time.sleep(10)
    finally:
        _stop(server)


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=6 * 3600,
    volumes={RUNS_DIR: volume},  # the OpenRouter key is attached per launch, in main: a served run needs none
)
def play_shard(
    run: str,
    jobs: list[tuple[str, int, int]],
    model: str,
    llm_url: str,
    record: bool,
    ignore_providers: list[str],
    max_turns: int | None = None,
    time_budget_s: float | None = None,
    history_turns: int = 20,
    keep_last_observations: int = 6,
    fresh_world: bool = True,
    served: bool = False,
    temperature: float = 1.0,
) -> list[dict]:
    """Play `jobs` (task, seed, repeat) one after another; return each episode's score. `max_turns` and
        `time_budget_s` replace every task's own cap and budget when set; `history_turns` and `keep_last_observations` are
        the agent loop's history window. `fresh_world` generates a new world per episode, as the eval needs; without it
        the shard keeps one world and restarts it only after a fault, which suits collecting training data. `served` marks
    `llm_url` as our own vLLM server rather than OpenRouter."""
    sys.path.insert(0, APP_DIR)
    from agent.llm_client import OpenAIChatClient  # noqa: PLC0415 - exists only inside the image
    from agent.loop import AgentConfig, run_episode  # noqa: PLC0415
    from mcgame.client import GameClient  # noqa: PLC0415

    out = Path(RUNS_DIR) / run
    (out / "logs").mkdir(parents=True, exist_ok=True)
    SERVER_DIR.mkdir(parents=True, exist_ok=True)
    rcon_password = secrets.token_hex(12)
    (SERVER_DIR / "eula.txt").write_text("eula=true\n")
    (SERVER_DIR / "server.properties").write_text(_server_properties(rcon_password))
    shutil.copy(f"{APP_DIR}/mineflayer/server-config/bukkit.yml", SERVER_DIR / "bukkit.yml")
    env = {**os.environ, "PYTHONPATH": APP_DIR, "RCON_PASSWORD": rcon_password,
           "MC_WORLDS": "127.0.0.1:25565:25575", "SIDECAR_PORT": str(SIDECAR_PORT),
           "VIEWER_PORT_BASE": "3100" if record else "", "VIEWER_PORTS": "1"}  # fmt: skip
    logs = out / "shard-logs"
    logs.mkdir(exist_ok=True)
    shard = f"{jobs[0][0]}-{jobs[0][1]}-r{jobs[0][2]}"
    results = []
    with contextlib.ExitStack() as files:
        service_log, recorder_log, server_log, side_log = (
            files.enter_context((logs / f"{shard}.{name}.log").open("ab"))
            for name in ("service", "recorder", "server", "sidecar")
        )
        service = subprocess.Popen(
            [sys.executable, "-m", "mcgame.server", "--backend", "mineflayer", "--port", str(GAME_PORT)],
            cwd=APP_DIR, env=env, stdout=service_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        recorder = None
        if record:
            recorder = subprocess.Popen(
                [sys.executable, f"{APP_DIR}/agent/record.py", "--sidecar", f"http://127.0.0.1:{SIDECAR_PORT}",
                 "--out", str(out / "logs"), "--fps", "2"],
                cwd=APP_DIR, env=env, stdout=recorder_log, stderr=subprocess.STDOUT,
            )  # fmt: skip
        _wait_for(f"http://127.0.0.1:{GAME_PORT}/v1/health", 60)
        game = GameClient(f"http://127.0.0.1:{GAME_PORT}")
        if served:  # as Halo's rollouts ask: the level top-level, and the stop a raw gpt-oss server needs
            client = OpenAIChatClient(
                base_url=llm_url, model=model, api_key="unused", temperature=temperature, max_tokens=4096,
                reasoning_effort="low",
            )  # fmt: skip
        else:
            client = OpenAIChatClient(
                base_url=llm_url, model=model, api_key=os.environ["OPENROUTER_API_KEY"], temperature=temperature,
                max_tokens=4096, stop=(), extra_body={"reasoning": {"effort": "low"},
                **({"provider": {"ignore": ignore_providers}} if ignore_providers else {})},
            )  # fmt: skip
        server = sidecar = None
        for task, seed, repeat in jobs:
            try:
                if server is None:
                    server = _start_world(rcon_password, server_log)
                    sidecar = subprocess.Popen(
                        ["node", "src/server.js"], cwd=f"{APP_DIR}/mineflayer", env=env, stdout=side_log,
                        stderr=subprocess.STDOUT,
                    )  # fmt: skip
                    _wait_for(f"http://127.0.0.1:{SIDECAR_PORT}/health", 60)
                client.extra_body["seed"] = repeat
                config = AgentConfig(
                    task=task, seed=seed, task_max_turns=max_turns, task_time_budget_s=time_budget_s,
                    history_turns=history_turns, keep_last_observations=keep_last_observations,
                )  # fmt: skip
                result = run_episode(game, client, config, log_dir=out / "logs" / f"r{repeat}")
                if record:  # the recorder encodes once the episode has left the sidecar's overview
                    video = out / "logs" / f"{result.episode_id}.mp4"
                    deadline = time.monotonic() + 120
                    while not video.exists() and time.monotonic() < deadline:
                        time.sleep(2)
                results.append({"task": task, "seed": seed, "repeat": repeat, "episode_id": result.episode_id,
                                "turns": result.turns, "done": result.done, "score": result.score})  # fmt: skip
                logger.warning("r%d %s seed %d: objective %.2f", repeat, task, seed, result.score["objective"])
            except Exception as error:  # an infrastructure fault costs this episode, not the shard
                results.append(
                    {"task": task, "seed": seed, "repeat": repeat, "error": f"{type(error).__name__}: {error}"}
                )
                logger.warning("r%d %s seed %d: failed: %s", repeat, task, seed, error)
                _stop(sidecar)  # a fault may have left the world or the sidecar broken: the next episode starts both
                _stop(server)
                server = sidecar = None
            finally:
                if fresh_world:
                    _stop(sidecar)
                    _stop(server)
                    server = sidecar = None
                volume.commit()
        _stop(sidecar)
        _stop(server)
        _stop(recorder)
        _stop(service)
    volume.commit()
    return results


@contextlib.contextmanager
def _serving(model: str, run: str):
    """Start `serve_model` for `model`, yield its OpenAI base URL once it answers, and stop it on the way out."""
    handoff = f"halo-mc-serve-{run}-{secrets.token_hex(4)}"  # its own Dict, so an older launch cannot stop it
    board = modal.Dict.from_name(handoff, create_if_missing=True)
    board.clear()
    call = serve_model.spawn(model, handoff)
    try:
        deadline = time.monotonic() + VLLM_START_S + 600
        while "url" not in board:
            try:
                call.get(timeout=0)
            except TimeoutError:
                pass
            else:
                raise RuntimeError("the vLLM server returned before publishing its URL")
            if time.monotonic() > deadline:
                raise TimeoutError("the vLLM server never published its URL")
            time.sleep(10)
        logger.warning("serving %s at %s", model, board["url"])
        yield f"{board['url']}/v1"
    finally:
        board["done"] = True
        try:
            call.get(timeout=300)
        except TimeoutError:
            call.cancel()
        modal.Dict.objects.delete(handoff)


@app.local_entrypoint()
def main(
    run: str,
    model: str = "openai/gpt-oss-20b",
    llm_url: str = "https://openrouter.ai/api/v1",
    tasks: str = "wood_age,stone_age,smelting,iron_age",
    seeds: int = 4,
    repeats: int = 3,
    shards: int = 8,
    record: bool = True,
    only: str = "",
    ignore_providers: str = "",
    max_turns: int = 0,
    time_budget_min: float = 0,
    history_turns: int = 20,
    keep_last_observations: int = 6,
    fresh_world: bool = True,
    serve: str = "",
    temperature: float = 1.0,
    out: str = str(Path.home() / "Documents/projects/mc-runs"),
) -> None:
    """`only` plays just the listed task:seed:repeat episodes; `ignore_providers` names OpenRouter providers to skip
    (one that cannot parse gpt-oss tool calls, say). `max_turns` and `time_budget_min` replace every task's own turn
    cap and game-time budget; 0 keeps the task's. `history_turns` and `keep_last_observations` set the agent loop's
    history (0 and 0 is the full history); `--no-fresh-world` reuses one world per container, for training data.
    `serve` plays against our own vLLM server of that model (a hub id or a path under /models) instead of `llm_url`."""
    sys.path.insert(0, str(_local))
    from agent.evaluate import summarize  # noqa: PLC0415 - the local side imports the repo's code by path
    from agent.loop import EpisodeResult  # noqa: PLC0415
    from halo_env.build_dataset import TEST_SEED_OFFSET  # noqa: PLC0415

    jobs = [
        (task, seed, repeat)
        for repeat in range(repeats)
        for task in tasks.split(",")
        for seed in range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + seeds)
    ]
    if only:
        jobs = [(task, int(seed), int(repeat)) for task, seed, repeat in (spec.split(":") for spec in only.split(","))]
    skipped = [name for name in ignore_providers.split(",") if name]
    parts = [jobs[index::shards] for index in range(shards) if jobs[index::shards]]
    limits = (max_turns or None, time_budget_min * 60 or None)
    history = (history_turns, keep_last_observations, fresh_world)
    with contextlib.ExitStack() as served:
        if serve:
            llm_url, model = served.enter_context(_serving(serve, run)), SERVED_MODEL
        calls = ((run, part, model, llm_url, record, skipped, *limits, *history, bool(serve), temperature) for part in parts)
        players = play_shard if serve else play_shard.with_options(secrets=[modal.Secret.from_name("openrouter")])
        rows = [row for part in players.starmap(calls) for row in part]
    played = [row for row in rows if "score" in row]
    results = [
        EpisodeResult(row["episode_id"], row["task"], row["seed"], row["turns"], row["done"], row["score"])
        for row in played
    ]
    summary = {
        "model": model,
        "provider": f"vLLM on Modal serving {serve}" if serve else llm_url,
        "tasks": sorted({t for t, _, _ in jobs}) if only else tasks.split(","),
        "seeds": sorted({s for _, s, _ in jobs}) if only else list(range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + seeds)),
        "repeats": len({r for _, _, r in jobs}) if only else repeats,
        **({"only": only} if only else {}),
        **({"max_turns": max_turns} if max_turns else {}),
        **({"time_budget_min": time_budget_min} if time_budget_min else {}),
        "history_turns": history_turns,
        "keep_last_observations": keep_last_observations,
        "fresh_world": fresh_world,
        "temperature": temperature,
        "failed": [row for row in rows if "error" in row],
        **summarize(results),
        "per_repeat": {
            f"r{n}": summarize([r for r, row in zip(results, played, strict=True) if row["repeat"] == n])
            for n in sorted({r for _, _, r in jobs})
        },  # fmt: skip
    }
    target = Path(out) / run
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(json.dumps(summary, indent=2))
    (target / "episodes.json").write_text(json.dumps(rows, indent=2))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for task, numbers in summary["tasks"].items():
        logger.info("%-10s solved %d/%d, mean objective %.2f", task, numbers["solved"], numbers["episodes"],
                    numbers["mean_objective"])  # fmt: skip
    logger.info("failed episodes: %d; summary -> %s", len(summary["failed"]), target / "summary.json")
