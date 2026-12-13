"""One eval shard: its own Paper 1.21.4 world, Mineflayer sidecar and game service, playing (task, seed, repeat) jobs.

Every episode starts on a freshly generated world, so every start of a seed is the same untouched terrain. Modal runs
one shard per container; the local eval runs several on one host, each on its own ports and server folder. Running a
server accepts the Minecraft EULA (https://aka.ms/MinecraftEULA), which the person launching the eval does.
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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.client import GameClient

from agent.evaluate import summarize
from agent.llm_client import OpenAIChatClient
from agent.loop import AgentConfig, EpisodeResult, run_episode

logger = logging.getLogger(__name__)

SERVER_START_S = 240  # a fresh world generates its spawn area before the server answers


@dataclass(frozen=True)
class ShardLayout:
    """Where one shard's processes live: the repo's minecraft folder, the server's folder, the Paper jar and ports."""

    app_dir: Path
    server_dir: Path
    paper_jar: Path
    game_port: int = 8766
    sidecar_port: int = 8780
    server_port: int = 25565
    rcon_port: int = 25575

    @classmethod
    def numbered(cls, app_dir: Path, root: Path, paper_jar: Path, index: int) -> "ShardLayout":
        """The layout of shard `index` among several on one host: every port and the server folder offset by it."""
        return cls(app_dir, root / f"shard-{index}", paper_jar, 8766 + index, 8780 + index * 2, 25565 + index,
                   25700 + index)  # fmt: skip


def build_jobs(tasks: str, seeds: int, repeats: int, only: str) -> list[tuple[str, int, int]]:
    """The (task, seed, repeat) episodes of an eval: `only` lists them as task:seed:repeat, otherwise every task on
    the first `seeds` test seeds, `repeats` times."""
    if only:
        return [(task, int(seed), int(repeat)) for task, seed, repeat in (spec.split(":") for spec in only.split(","))]
    return [
        (task, seed, repeat)
        for repeat in range(repeats)
        for task in tasks.split(",")
        for seed in range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + seeds)
    ]


def server_properties(rcon_password: str, layout: ShardLayout) -> str:
    return "\n".join(
        [
            f"server-port={layout.server_port}",
            "online-mode=false",
            "allow-flight=true",  # the paused player hangs where the action left it; Paper would kick it as flying
            "enable-rcon=true",
            f"rcon.port={layout.rcon_port}",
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


def wait_for(url: str, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"{url} did not answer within {seconds:.0f} s")


def stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()


def _accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def _start_world(layout: ShardLayout, log) -> subprocess.Popen:
    """A fresh world: the old one is deleted, the server started and waited for until it accepts RCON."""
    for name in ("world", "world_nether", "world_the_end"):
        shutil.rmtree(layout.server_dir / name, ignore_errors=True)
    # The last server's log already says "Done", which would read as this one being ready before it listens.
    latest = layout.server_dir / "logs" / "latest.log"
    latest.unlink(missing_ok=True)
    server = subprocess.Popen(
        ["java", "-Xms2G", "-Xmx3G", "-jar", str(layout.paper_jar), "--nogui"],
        cwd=layout.server_dir, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    deadline = time.monotonic() + SERVER_START_S
    while time.monotonic() < deadline:
        if latest.exists() and "Done (" in latest.read_text() and _accepts(layout.server_port) and _accepts(
            layout.rcon_port
        ):
            return server
        if server.poll() is not None:
            raise RuntimeError("the Minecraft server exited while starting; see its log")
        time.sleep(1)
    raise TimeoutError(f"the Minecraft server did not finish starting within {SERVER_START_S} s")


def play_jobs(
    jobs: list[tuple[str, int, int]],
    out: Path,
    client: OpenAIChatClient,
    layout: ShardLayout,
    *,
    record: bool = False,
    max_turns: int | None = None,
    time_budget_s: float | None = None,
    history_turns: int = 20,
    keep_last_observations: int = 6,
    fresh_world: bool = True,
    after_episode: Callable[[], None] = lambda: None,
) -> list[dict]:
    """Play `jobs` one after another on this shard and return each episode's score, or its error: an infrastructure
    fault costs that episode, not the shard. `max_turns` and `time_budget_s` replace every task's own cap and budget
    when set; `history_turns` and `keep_last_observations` are the agent loop's history window. `fresh_world` generates
    a new world per episode, as the eval needs; without it the shard keeps one world and restarts it only after a
    fault, which suits collecting training data. `after_episode` runs after each episode (Modal commits its volume)."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    layout.server_dir.mkdir(parents=True, exist_ok=True)
    rcon_password = secrets.token_hex(12)
    (layout.server_dir / "eula.txt").write_text("eula=true\n")
    (layout.server_dir / "server.properties").write_text(server_properties(rcon_password, layout))
    shutil.copy(layout.app_dir / "mineflayer/server-config/bukkit.yml", layout.server_dir / "bukkit.yml")
    env = {**os.environ, "PYTHONPATH": str(layout.app_dir), "RCON_PASSWORD": rcon_password,
           "MC_WORLDS": f"127.0.0.1:{layout.server_port}:{layout.rcon_port}", "SIDECAR_PORT": str(layout.sidecar_port),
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
            [sys.executable, "-m", "mcgame.server", "--backend", "mineflayer", "--port", str(layout.game_port),
             "--option", f"url=http://127.0.0.1:{layout.sidecar_port}"],
            cwd=layout.app_dir, env=env, stdout=service_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        recorder = None
        if record:
            recorder = subprocess.Popen(
                [sys.executable, str(layout.app_dir / "agent/record.py"), "--sidecar",
                 f"http://127.0.0.1:{layout.sidecar_port}", "--out", str(out / "logs"), "--fps", "2"],
                cwd=layout.app_dir, env=env, stdout=recorder_log, stderr=subprocess.STDOUT,
            )  # fmt: skip
        wait_for(f"http://127.0.0.1:{layout.game_port}/v1/health", 60)
        game = GameClient(f"http://127.0.0.1:{layout.game_port}")
        server = sidecar = None
        for task, seed, repeat in jobs:
            try:
                if server is None:
                    server = _start_world(layout, server_log)
                    sidecar = subprocess.Popen(
                        ["node", "src/server.js"], cwd=layout.app_dir / "mineflayer", env=env, stdout=side_log,
                        stderr=subprocess.STDOUT,
                    )  # fmt: skip
                    wait_for(f"http://127.0.0.1:{layout.sidecar_port}/health", 60)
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
                stop(sidecar)  # a fault may have left the world or the sidecar broken: the next episode starts both
                stop(server)
                server = sidecar = None
            finally:
                if fresh_world:
                    stop(sidecar)
                    stop(server)
                    server = sidecar = None
                after_episode()
        stop(sidecar)
        stop(server)
        stop(recorder)
        stop(service)
    return results


def write_summary(rows: list[dict], jobs: list[tuple[str, int, int]], target: Path, **settings) -> dict:
    """Write <target>/summary.json (the run's `settings`, its failed episodes and the scores overall and per repeat)
    and <target>/episodes.json (every row), log the per-task numbers and return the summary."""
    played = [row for row in rows if "score" in row]
    results = [
        EpisodeResult(row["episode_id"], row["task"], row["seed"], row["turns"], row["done"], row["score"])
        for row in played
    ]
    summary = {
        **settings,
        "failed": [row for row in rows if "error" in row],
        **summarize(results),
        "per_repeat": {
            f"r{n}": summarize([r for r, row in zip(results, played, strict=True) if row["repeat"] == n])
            for n in sorted({r for _, _, r in jobs})
        },  # fmt: skip
    }
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(json.dumps(summary, indent=2))
    (target / "episodes.json").write_text(json.dumps(rows, indent=2))
    for task, numbers in summary["tasks"].items():
        logger.info("%-10s solved %d/%d, mean objective %.2f", task, numbers["solved"], numbers["episodes"],
                    numbers["mean_objective"])  # fmt: skip
    logger.info("failed episodes: %d; summary -> %s", len(summary["failed"]), target / "summary.json")
    return summary
