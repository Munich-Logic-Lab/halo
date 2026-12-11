"""Collect training episodes: one model plays train seeds on a running game service, and a stopped run resumes.

    PYTHONPATH=competition/minecraft python3 -m agent.collect --openrouter --ignore-providers CoreWeave,Parasail,Groq \\
        --llm-url https://openrouter.ai/api/v1 --model openai/gpt-oss-120b --api-key-env OPENROUTER_API_KEY \\
        --game-url http://localhost:8766 --workers 3 --keep-last-observations 3 \\
        --plan smelting=40 iron_age=60 into_the_nether=20 --seed-base 30000 --out <dir>

`--plan task=count` plays seeds seed_base .. seed_base+count-1 of each task once, the tasks interleaved so that a run
stopped early keeps the plan's mix. Each episode appends its score, or its error, to <out>/episodes.jsonl. A rerun
skips what finished there and plays a failed episode again until it has failed twice. Once `--stop-file` exists, the
episodes in play finish and no more start. halo_env/build_sft_dataset.py reads the logs under <out>/logs/.
Standard library only.
"""

import argparse
import json
import logging
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.client import GameClient, GameServiceError

from agent.evaluate import play_episode, summarize
from agent.llm_client import DEFAULT_STOP_TOKENS, LLMClientError, OpenAIChatClient
from agent.loop import AgentConfig, EpisodeResult

logger = logging.getLogger(__name__)

MAX_FAILURES = 2  # per episode, over reruns: a seed that keeps faulting is left out rather than retried forever


def parse_plan(specs: list[str]) -> dict[str, int]:
    """`task=count` entries as {task: count}; raises ValueError on a malformed entry or a count below 1."""
    plan = {}
    for spec in specs:
        task, _, count = spec.partition("=")
        if not task or not count.isdigit() or int(count) < 1:
            raise ValueError(f"plan entry {spec!r} is not task=count with a count of at least 1")
        plan[task] = int(count)
    return plan


def planned_jobs(plan: dict[str, int], seed_base: int) -> list[tuple[str, int]]:
    """Every (task, seed) of the plan, the tasks interleaved seed by seed."""
    return [
        (task, seed_base + index)
        for index in range(max(plan.values()))
        for task, count in plan.items()
        if index < count
    ]


def read_record(path: Path) -> tuple[list[dict], Counter]:
    """The finished episodes' rows in `path`, and the failures counted per (task, seed)."""
    finished, failures = [], Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "score" in row:
                finished.append(row)
            else:
                failures[row["task"], row["seed"]] += 1
    return finished, failures


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game-url", default="http://localhost:8766")
    parser.add_argument("--llm-url", required=True, help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="", help="env variable holding the API key")
    parser.add_argument(
        "--openrouter",
        action="store_true",
        help="the endpoint is OpenRouter: the reasoning effort goes in its `reasoning` object, and no <|call|> stop",
    )
    parser.add_argument("--ignore-providers", default="", help="with --openrouter: providers to skip, comma-separated")
    parser.add_argument("--plan", nargs="+", required=True, metavar="TASK=COUNT")
    parser.add_argument("--seed-base", type=int, required=True, help="first train seed of every task")
    parser.add_argument("--workers", type=int, default=1, help="episodes at once; at most the backend's worlds")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--history-turns", type=int, default=0, help="0 keeps the full history, matching training")
    parser.add_argument("--keep-last-observations", type=int, required=True, help="the training config's value")
    parser.add_argument(
        "--max-no-tool-retries",
        type=int,
        default=AgentConfig.max_no_tool_retries,
        help="replies without a tool call in a row an episode survives; the rows leave those replies out",
    )
    parser.add_argument("--stop-file", type=Path, help="once this file exists, no new episode starts")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        plan = parse_plan(args.plan)
    except ValueError as error:
        parser.error(str(error))
    if args.seed_base < 0 or args.seed_base + max(plan.values()) > TEST_SEED_OFFSET:
        parser.error(
            f"the plan's seeds must lie in 0 .. {TEST_SEED_OFFSET - 1}; test seeds start at {TEST_SEED_OFFSET}"
        )
    if args.ignore_providers and not args.openrouter:
        parser.error("--ignore-providers applies to OpenRouter only; pass --openrouter")

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.api_key_env and not api_key:
        raise SystemExit(f"environment variable {args.api_key_env!r} is unset or empty")
    game = GameClient(args.game_url)
    if not game.health().get("ok"):
        raise SystemExit(f"game service at {args.game_url} is not healthy")
    providers = [name for name in args.ignore_providers.split(",") if name]

    def client() -> OpenAIChatClient:
        if args.openrouter:
            extra = {"reasoning": {"effort": args.reasoning_effort}}
            if providers:
                extra["provider"] = {"ignore": providers}
            return OpenAIChatClient(
                base_url=args.llm_url, model=args.model, api_key=api_key, temperature=args.temperature,
                max_tokens=args.max_tokens, stop=(), extra_body=extra,
            )  # fmt: skip
        return OpenAIChatClient(
            base_url=args.llm_url, model=args.model, api_key=api_key, temperature=args.temperature,
            max_tokens=args.max_tokens, stop=DEFAULT_STOP_TOKENS, reasoning_effort=args.reasoning_effort,
        )  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "episodes.jsonl"
    finished, failures = read_record(record)
    done = {(row["task"], row["seed"]) for row in finished}
    jobs = [job for job in planned_jobs(plan, args.seed_base) if job not in done and failures[job] < MAX_FAILURES]
    logger.info("%d of the plan's %d episodes left to play", len(jobs), sum(plan.values()))
    write = threading.Lock()

    def play(job: tuple[str, int]) -> None:
        task, seed = job
        if args.stop_file is not None and args.stop_file.exists():
            return
        config = AgentConfig(
            task=task,
            seed=seed,
            model=args.model,
            history_turns=args.history_turns,
            keep_last_observations=args.keep_last_observations,
            max_no_tool_retries=args.max_no_tool_retries,
        )
        try:
            result = play_episode(game, client(), config, args.out / "logs")
        except (GameServiceError, LLMClientError, OSError) as error:  # a fault costs this episode, not the run
            row = {"task": task, "seed": seed, "error": f"{type(error).__name__}: {error}"}
            logger.warning("%s seed %d: failed: %s", task, seed, error)
        else:
            row = {
                "task": task, "seed": seed, "episode_id": result.episode_id, "turns": result.turns,
                "done": result.done, "score": result.score,
            }  # fmt: skip
            logger.info(
                "%s seed %d: objective %.2f%s, %d turns", task, seed, result.score["objective"],
                " solved" if result.score["root_reached"] else "", result.turns,
            )  # fmt: skip
        with write, record.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(play, jobs))

    finished, failures = read_record(record)
    results = [
        EpisodeResult(row["episode_id"], row["task"], row["seed"], row["turns"], row["done"], row["score"])
        for row in finished
    ]
    summary = {
        "model": args.model,
        "llm_url": args.llm_url,
        "ignore_providers": providers,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "history_turns": args.history_turns,
        "keep_last_observations": args.keep_last_observations,
        "max_no_tool_retries": args.max_no_tool_retries,
        "plan": plan,
        "seed_base": args.seed_base,
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "failures": sum(failures.values()),
        **summarize(results),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for task, numbers in summary["tasks"].items():
        logger.info(
            "%-16s solved %d/%d, mean objective %.2f", task, numbers["solved"], numbers["episodes"],
            numbers["mean_objective"],
        )  # fmt: skip


if __name__ == "__main__":
    main()
