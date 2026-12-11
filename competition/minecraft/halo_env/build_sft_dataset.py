"""Write the SFT warm-start dataset from logged episodes: one row per kept turn, rendered as GRPO trains that turn.

    PYTHONPATH=competition/minecraft python3 competition/minecraft/halo_env/build_sft_dataset.py \\
        --logs <run>/logs [<run>/logs ...] --out <dataset dir> --keep-last-observations 3

A row is the history the environment shows before a turn (refused calls as `Error: <reply>`, no-tool turns and our
nudges left out, older replies cut as `keep_last_observations` cuts them) plus that turn's reasoning and tool call,
the last message, which is the only one trained (`train_on_last_assistant_only`). A turn is kept when the game ran it
(`action_valid`), it did not fail, it claimed no goal falsely, and it came no later than the episode's last new
milestone, so a solved episode keeps all its working turns and an unsolved one the stretch that made progress. A
`wait` is never kept, and at most `MAX_GOAL_EDITS` `plan` and `drop` turns per episode: those always succeed, so a
filter that only drops failures would leave them overrepresented, and a model trained on them learns to stall. Logs
from test seeds are refused: they belong to the eval. Standard library only.
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from mcgame.history import replies_to_shorten, shortened_reply

from halo_env.build_dataset import TEST_SEED_OFFSET

logger = logging.getLogger(__name__)

REASONING_EFFORT = "low"  # the training config's environment_kwargs.reasoning_effort
FAILED_PREFIX = "last action: failed"
STALLING_TOOLS = frozenset({"wait"})
GOAL_EDITS = frozenset({"plan", "drop"})
MAX_GOAL_EDITS = 3  # per episode: enough to lay out and revise a plan, short of churning it
# What Halo's vLLM reasoning parser leaves of the harmony markers around a turn's analysis, decoded as words.
CHANNEL_RESIDUE = ("analysis", "assistant")


def _tool_call(raw_calls) -> dict:
    calls = json.loads(raw_calls) if isinstance(raw_calls, str) else raw_calls
    function = calls[0]["function"]
    return {
        "id": calls[0]["id"],
        "type": "function",
        "function": {"name": function["name"], "arguments": function["arguments"]},
    }


def clean_reasoning(text: str) -> str:
    """`text` without the channel words a served turn's reasoning carries at both ends; other text is unchanged."""
    head, tail = CHANNEL_RESIDUE
    if text.startswith(head) and text.endswith(tail):
        return text[len(head) : -len(tail)]
    return text


def _view(history: list[dict], keep_last_observations: int) -> list[dict]:
    shorten = replies_to_shorten([message["role"] for message in history], keep_last_observations)
    return [
        {**message, "content": shortened_reply(message["content"])} if index in shorten else message
        for index, message in enumerate(history)
    ]


def _progress_cut(steps: list[dict]) -> int:
    """Index of the last step that reached a new milestone or the root; -1 when none did."""
    cut, reached = -1, 0
    for index, step in enumerate(steps):
        score = step.get("score") or {}
        count = len(score.get("milestones_reached", []))
        if count > reached or score.get("root_reached"):
            cut, reached = index, count
    return cut


def episode_rows(sft_row: dict, steps: list[dict], keep_last_observations: int) -> list[dict]:
    """The rows one logged episode yields. Raises ValueError when its steps and messages do not line up."""
    messages = sft_row["messages"]
    assistants = [message for message in messages if message["role"] == "assistant"]
    if len(assistants) == len(steps) + 1 and not assistants[-1].get("tool_calls"):
        assistants.pop()  # the reply without a call that ended the episode, which the loop logs as no step
    if len(assistants) != len(steps):
        raise ValueError(f"{len(assistants)} assistant messages against {len(steps)} logged steps")
    replies = {message.get("tool_call_id"): message for message in messages if message["role"] == "tool"}
    cut = _progress_cut(steps)
    tools = json.dumps(sft_row["tools"])  # JSON text: Arrow would merge the schemas' keys and fill the gaps with nulls
    history = list(messages[:2])  # the system prompt and the task with the first observation
    false_claims = 0
    goal_edits = 0
    rows = []
    for index, (assistant, step) in enumerate(zip(assistants, steps, strict=True)):
        if not step.get("tool") or step.get("args") is None:
            continue  # no tool call, or arguments the loop could not parse: the environment never runs either
        call = _tool_call(assistant["tool_calls"])
        reply = replies[call["id"]]["content"]
        valid = bool(step["action_valid"])
        claims = (step.get("score") or {}).get("false_claims", false_claims)
        name = call["function"]["name"]
        worked = valid and not reply.startswith(FAILED_PREFIX) and claims == false_claims
        edits_left = name not in GOAL_EDITS or goal_edits < MAX_GOAL_EDITS
        if worked and index <= cut and name not in STALLING_TOOLS and edits_left:
            goal_edits += name in GOAL_EDITS
            target = {
                "role": "assistant",
                "content": clean_reasoning(step.get("reasoning") or ""),
                "tool_calls": [call],
            }
            rows.append(
                {
                    "prompt": [*_view(history, keep_last_observations), target],
                    "tools": tools,
                    "reasoning_effort": REASONING_EFFORT,
                    "task": step["task"],
                    "seed": int(step["seed"]),
                    "episode_id": step["episode_id"],
                    "step": index,
                }
            )
        false_claims = claims
        history.append({"role": "assistant", "content": assistant.get("content") or "", "tool_calls": [call]})
        history.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": reply if valid else f"Error: {reply}",
            }
        )
    return rows


def _logged_episodes(log_dirs: list[Path], unreadable: list[Path]):
    """Each episode's paths and records; one whose files are cut off mid-write lands in `unreadable` instead."""
    for log_dir in log_dirs:
        for sft_path in sorted(log_dir.rglob("*.sft.jsonl")):
            steps_path = sft_path.with_name(sft_path.name.replace(".sft.jsonl", ".steps.jsonl"))
            try:
                sft_row = json.loads(sft_path.read_text().splitlines()[0])
                steps = [json.loads(line) for line in steps_path.read_text().splitlines() if line.strip()]
            except (json.JSONDecodeError, IndexError, FileNotFoundError):
                unreadable.append(sft_path)
                continue
            yield sft_path, sft_row, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", nargs="+", required=True, type=Path, help="folders holding *.sft.jsonl episodes")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--keep-last-observations", type=int, required=True, help="the training config's value")
    parser.add_argument("--test-fraction", type=float, default=0.02, help="share of episodes held out for eval loss")
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    by_episode: dict[str, list[dict]] = {}
    unreadable: list[Path] = []
    for path, sft_row, steps in _logged_episodes(args.logs, unreadable):
        if not steps:
            continue
        seed = int(steps[0]["seed"])
        if seed >= TEST_SEED_OFFSET:
            raise ValueError(
                f"{path} plays test seed {seed}; eval episodes must not train. Pass train-seed logs only."
            )
        try:
            by_episode[steps[0]["episode_id"]] = episode_rows(sft_row, steps, args.keep_last_observations)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

    episodes = sorted(by_episode)
    random.Random(args.split_seed).shuffle(episodes)
    held_out = set(episodes[: round(len(episodes) * args.test_fraction)])
    splits = {"train": [], "test": []}
    for episode in sorted(by_episode):
        splits["test" if episode in held_out else "train"].extend(by_episode[episode])
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (args.out / f"{split}.jsonl").open("w") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        logger.info("%s: %d rows -> %s", split, len(rows), args.out / f"{split}.jsonl")
    per_task = Counter(row["task"] for row in splits["train"])
    useful = sum(bool(rows) for rows in by_episode.values())
    logger.info(
        "episodes: %d read, %d with kept turns; train rows per task: %s", len(by_episode), useful, dict(per_task)
    )
    if unreadable:
        logger.warning(
            "%d episodes skipped, their logs cut off mid-write: %s", len(unreadable), [p.name for p in unreadable]
        )


if __name__ == "__main__":
    main()
