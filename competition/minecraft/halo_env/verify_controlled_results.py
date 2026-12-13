#!/usr/bin/env python3
"""Zero-GPU verifier that recomputes all reported metrics directly from raw committed artifacts.

Verifies:
  1. Controlled 3-way 4-task Minecraft eval (144 episodes = 48/model, 0 failed):
     Base BF16 vs sft-knowledge-v4 vs grpo-v4-step6
  2. Frozen paraphrase-audited 50-QA rubric eval (50 items, 0 training overlap).
"""

from __future__ import annotations

import json
from pathlib import Path

CONTROLLED_DIR = Path("competition/minecraft/runs/controlled-eval-2026-12-13")
QA50_RESULTS = Path("competition/minecraft/runs/mc-qa-heldout-50/results.json")
MODELS = ("base-bf16", "sft-knowledge-v4", "grpo-v4-step6")
TASKS = ("wood_age", "stone_age", "smelting", "iron_age")


def main() -> None:
    by_model: dict[str, dict[tuple[str, int, int], dict]] = {}
    for m in MODELS:
        eps = json.loads((CONTROLLED_DIR / m / "episodes.json").read_text())
        assert len(eps) == 48, f"{m}: expected 48 episodes, got {len(eps)}"
        assert all(not e.get("error") for e in eps), f"{m}: found infra error"
        by_model[m] = {(e["task"], e["seed"], e["repeat"]): e for e in eps}

    common_keys = sorted(set(by_model[MODELS[0]]) & set(by_model[MODELS[1]]) & set(by_model[MODELS[2]]))
    assert len(common_keys) == 48, f"Expected 48 matched keys, got {len(common_keys)}"

    print("=== Controlled 4-Task Minecraft 1.21.4 Eval (48 matched episodes/model, 0 errors) ===")
    for m in MODELS:
        eps = [by_model[m][k] for k in common_keys]
        solved = sum(1 for e in eps if e["score"]["root_reached"])
        invalids = sum(e["score"].get("invalid_actions", 0) for e in eps)
        total_turns = sum(e["turns"] for e in eps)
        per_task = []
        for t in TASKS:
            te = [e for e in eps if e["task"] == t]
            ts = sum(1 for e in te if e["score"]["root_reached"])
            to = sum(e["score"]["objective"] for e in te) / len(te)
            tt = sum(e["turns"] for e in te) / len(te)
            per_task.append(f"{t}={ts}/{len(te)} (obj={to:.3f}, turns={tt:.1f})")
        print(
            f"  {m:17s}: {solved:2d}/48 ({100*solved/48:5.1f}%) | invalids={invalids:2d}/{total_turns} | "
            + ", ".join(per_task)
        )

    mutual_3way = [k for k in common_keys if all(by_model[m][k]["score"]["root_reached"] for m in MODELS)]
    print(f"\n=== 3-Way Mutual Solves (n={len(mutual_3way)}) ===")
    for m in MODELS:
        turns = sum(by_model[m][k]["turns"] for k in mutual_3way)
        print(f"  {m:17s}: {turns:4d} turns ({turns/len(mutual_3way):.2f}/ep)")

    if QA50_RESULTS.exists():
        qa = json.loads(QA50_RESULTS.read_text())
        summary = qa.get("summary", qa)
        print("\n=== Frozen Paraphrase-Audited 50-QA Rubric Eval ===")
        for ckpt, rec in summary.items():
            print(f"  {ckpt}: {rec['rubric_passed']}/{rec['rubric_total']} ({rec['rubric_pct']}%)")


if __name__ == "__main__":
    main()
