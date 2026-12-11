"""Write the task dataset Halo trains and evaluates on: one row per (task, seed), train and test seeds disjoint.

    PYTHONPATH=competition/minecraft python3 competition/minecraft/halo_env/build_dataset.py --out <dir>

Writes `<dir>/train.jsonl` and `<dir>/test.jsonl` with columns `prompt`, `task` and `seed`. The environment
replaces the prompt with the game's own task text, so `prompt` only labels the row. `--weights` sets the train
split's task mix: `--train-rows 2000 --weights smelting=0.35 iron_age=0.4 ...` gives each task its share of rows, one
seed per row. Standard library only.
"""

import argparse
import json
import logging
from pathlib import Path

from mcgame.tasks import TASKS

logger = logging.getLogger(__name__)

# Test seeds start here, far above any train seed, so the two splits never share a world.
TEST_SEED_OFFSET = 1_000_000


def build_rows(task_ids: list[str], seeds: range) -> list[dict]:
    return [{"prompt": TASKS[task_id].goal, "task": task_id, "seed": seed} for task_id in task_ids for seed in seeds]


def parse_weights(specs: list[str]) -> dict[str, float]:
    """`task=share` pairs as a mapping. Raises ValueError on an unknown task, a malformed pair or a share not above 0."""
    weights = {}
    for spec in specs:
        task, _, share = spec.partition("=")
        if task not in TASKS or not share:
            raise ValueError(f"{spec!r}: expected task=share with a task among {sorted(TASKS)}")
        weights[task] = float(share)
        if weights[task] <= 0:
            raise ValueError(f"{spec!r}: a share must be above 0")
    return weights


def weighted_rows(weights: dict[str, float], total: int) -> list[dict]:
    """About `total` rows split by the shares (normalized), each task on seeds 0, 1, 2, ..."""
    norm = sum(weights.values())
    return [row for task, share in weights.items() for row in build_rows([task], range(round(total * share / norm)))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", nargs="*", default=sorted(TASKS), help="task ids (default: all)")
    parser.add_argument("--train-seeds", type=int, default=200)
    parser.add_argument("--test-seeds", type=int, default=20)
    parser.add_argument("--weights", nargs="*", default=[], metavar="TASK=SHARE", help="the train split's task mix")
    parser.add_argument("--train-rows", type=int, default=0, help="train rows split by --weights")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    unknown = sorted(set(args.tasks) - set(TASKS))
    if unknown:
        parser.error(f"unknown tasks {unknown}; known: {sorted(TASKS)}")
    if bool(args.weights) != bool(args.train_rows):
        parser.error("--weights and --train-rows go together")
    if args.weights:
        try:
            weights = parse_weights(args.weights)
        except ValueError as error:
            parser.error(str(error))
        args.tasks = list(weights)
        args.train_seeds = max(round(args.train_rows * share / sum(weights.values())) for share in weights.values())
    if args.train_seeds > TEST_SEED_OFFSET:
        parser.error(f"--train-seeds must stay below {TEST_SEED_OFFSET} so train and test seeds stay disjoint")
    args.out.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": weighted_rows(weights, args.train_rows)
        if args.weights
        else build_rows(args.tasks, range(args.train_seeds)),
        "test": build_rows(args.tasks, range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + args.test_seeds)),
    }
    for split, rows in splits.items():
        with (args.out / f"{split}.jsonl").open("w") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
        logger.info("%s: %d rows -> %s", split, len(rows), args.out / f"{split}.jsonl")


if __name__ == "__main__":
    main()
