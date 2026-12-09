"""Write the task dataset Halo trains and evaluates on: one row per (task, seed), train and test seeds disjoint.

    PYTHONPATH=competition/minecraft python3 competition/minecraft/halo_env/build_dataset.py --out <dir>

Writes `<dir>/train.jsonl` and `<dir>/test.jsonl` with columns `prompt`, `task` and `seed`. The environment
replaces the prompt with the game's own task text, so `prompt` only labels the row. Standard library only.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", nargs="*", default=sorted(TASKS), help="task ids (default: all)")
    parser.add_argument("--train-seeds", type=int, default=200)
    parser.add_argument("--test-seeds", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    unknown = sorted(set(args.tasks) - set(TASKS))
    if unknown:
        parser.error(f"unknown tasks {unknown}; known: {sorted(TASKS)}")
    if args.train_seeds > TEST_SEED_OFFSET:
        parser.error(f"--train-seeds must stay below {TEST_SEED_OFFSET} so train and test seeds stay disjoint")
    args.out.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": build_rows(args.tasks, range(args.train_seeds)),
        "test": build_rows(args.tasks, range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + args.test_seeds)),
    }
    for split, rows in splits.items():
        with (args.out / f"{split}.jsonl").open("w") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
        logger.info("%s: %d rows -> %s", split, len(rows), args.out / f"{split}.jsonl")


if __name__ == "__main__":
    main()
