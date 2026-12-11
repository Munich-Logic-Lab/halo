"""The eval command: one model plays a fixed set of tasks on held-out seeds; success and score per task.

    PYTHONPATH=competition/minecraft python3 -m agent.evaluate \\
        --llm-url https://openrouter.ai/api/v1 --model openai/gpt-oss-20b --api-key-env OPENROUTER_API_KEY \\
        --game-url http://localhost:8766 --out /tmp/mc-eval/gpt-oss-20b

The set is EVAL_TASKS on the first --seeds test seeds (never trained on, see halo_env.build_dataset), each played
--repeats times with a different sampling seed. It writes the episode logs under <out>/logs/r<n>/, the numbers to
<out>/summary.json and the run browser to <out>/runs.html. Standard library only.
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.client import GameClient, GameServiceError

from agent.llm_client import DEFAULT_STOP_TOKENS, OpenAIChatClient
from agent.loop import AgentConfig, EpisodeResult, run_episode
from agent.report import build_page

logger = logging.getLogger(__name__)

EVAL_TASKS = ("wood_age", "stone_age", "smelting", "iron_age")


def summarize(results: list[EpisodeResult]) -> dict:
    """Per task and overall: episodes, solved, success rate, mean objective, mean turns and deaths."""

    def stats(group: list[EpisodeResult]) -> dict:
        count = len(group)
        solved = sum(bool(r.score["root_reached"]) for r in group)
        return {
            "episodes": count,
            "solved": solved,
            "success_rate": solved / count if count else 0.0,
            "mean_objective": sum(float(r.score["objective"]) for r in group) / count if count else 0.0,
            "mean_turns": sum(r.turns for r in group) / count if count else 0.0,
            "mean_deaths": sum(int(r.score["deaths"]) for r in group) / count if count else 0.0,
        }

    tasks = sorted(
        {r.task for r in results}, key=lambda t: EVAL_TASKS.index(t) if t in EVAL_TASKS else len(EVAL_TASKS)
    )
    return {
        "overall": stats(results),
        "tasks": {task: stats([r for r in results if r.task == task]) for task in tasks},
    }


def play_episode(game: GameClient, client: OpenAIChatClient, config: AgentConfig, log_dir: Path) -> EpisodeResult:
    """Play one episode, logged under `log_dir`. One the game service fails is played again once; a second failure
    raises."""
    try:
        return run_episode(game, client, config, log_dir=log_dir)
    except GameServiceError as error:
        # The sidecar can drop under load; a failed batch costs hours, a retry costs one episode.
        logger.warning("%s seed %d: game error (%s); playing the episode again", config.task, config.seed, error)
        time.sleep(20)
        return run_episode(game, client, config, log_dir=log_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game-url", default="http://localhost:8766")
    parser.add_argument("--llm-url", required=True, help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", default="", help="checkpoint id or path, recorded in summary.json")
    parser.add_argument("--api-key-env", default="", help="env variable holding the API key")
    parser.add_argument("--tasks", nargs="+", default=list(EVAL_TASKS))
    parser.add_argument("--seeds", type=int, default=8, help="test seeds per task")
    parser.add_argument(
        "--repeats", type=int, default=3, help="runs per task and seed, each with its own sampling seed"
    )
    parser.add_argument("--workers", type=int, default=1, help="episodes at once; at most the backend's worlds")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument(
        "--no-stop-call",
        action="store_true",
        help="do not stop at <|call|>; for routers like OpenRouter (a raw gpt-oss vLLM server needs the stop)",
    )
    parser.add_argument("--history-turns", type=int, default=0, help="0 keeps the full history, matching training")
    parser.add_argument(
        "--keep-last-observations",
        type=int,
        default=0,
        help="0 keeps every observation verbatim, matching training rollouts",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.api_key_env and not api_key:
        raise SystemExit(f"environment variable {args.api_key_env!r} is unset or empty")
    game = GameClient(args.game_url)
    health = game.health()
    if not health.get("ok"):
        raise SystemExit(f"game service at {args.game_url} is not healthy")
    backend = health.get("backend", "")
    started_utc = datetime.now(UTC).isoformat(timespec="seconds")

    def play(job: tuple[int, str, int]) -> EpisodeResult:
        repeat, task, seed = job
        client = OpenAIChatClient(
            base_url=args.llm_url,
            model=args.model,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stop=DEFAULT_STOP_TOKENS if not args.no_stop_call else (),
            reasoning_effort=args.reasoning_effort,
            extra_body={"seed": repeat},
        )
        config = AgentConfig(
            task=task,
            seed=seed,
            model=args.model,
            history_turns=args.history_turns,
            keep_last_observations=args.keep_last_observations,
        )
        result = play_episode(game, client, config, args.out / "logs" / f"r{repeat}")
        logger.info(
            "r%d %s seed %d: objective %.2f%s, %d turns",
            repeat, task, seed, result.score["objective"], " solved" if result.score["root_reached"] else "",
            result.turns,
        )  # fmt: skip
        return result

    seeds = range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + args.seeds)
    jobs = [(repeat, task, seed) for repeat in range(args.repeats) for task in args.tasks for seed in seeds]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(play, jobs))

    summary = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "backend": backend,
        "stop": DEFAULT_STOP_TOKENS if not args.no_stop_call else None,
        "reasoning_effort": args.reasoning_effort,
        "history_turns": args.history_turns,
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tasks": args.tasks,
        "seeds": list(seeds),
        "repeats": args.repeats,
        "temperature": args.temperature,
        **summarize(results),
        "per_repeat": {
            f"r{n}": summarize([r for j, r in zip(jobs, results, strict=True) if j[0] == n])
            for n in range(args.repeats)
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    runs = [(f"{args.model} r{n}", args.out / "logs" / f"r{n}") for n in range(args.repeats)]
    page, _ = build_page([(label, path) for label, path in runs if path.is_dir()], args.out.resolve())
    (args.out / "runs.html").write_text(page, encoding="utf-8")
    for task, numbers in summary["tasks"].items():
        logger.info(
            "%-10s solved %d/%d, mean objective %.2f", task, numbers["solved"], numbers["episodes"],
            numbers["mean_objective"],
        )  # fmt: skip
    logger.info("summary -> %s, run browser -> %s", args.out / "summary.json", args.out / "runs.html")


if __name__ == "__main__":
    main()
