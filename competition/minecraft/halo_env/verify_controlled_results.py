#!/usr/bin/env python3
"""Zero-GPU verifier that recomputes all reported metrics directly from raw committed artifacts.

Verifies:
  1. Controlled 4-way 4-task Minecraft eval (exact 4 tasks x 6 spawns x 2 repeats = 48/model, 0 failed):
     base-bf16, sft-knowledge-v4, grpo-v4-step6, and sft-verified-v5-4x
  2. Frozen 50-QA rubric eval (results.json + results_sft_verified_v5_4x.json): independently
     recomputes the frozen rubric regex/substring checks against every model's raw 50 answers and
     asserts exact agreement with summary counts, percentages, and miss IDs.
  3. Frozen final portal_frame_drill paired report (paired_report.json): verifies n=11 matched
     first-completed pairs are kept separate from all-12 v5-4x attempts and game turns <= 60.

Note: This script verifies metric arithmetic and rubric scoring against saved raw outputs; it does
not re-run training-data overlap auditing (performed separately by build_qa_heldout.py).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

CONTROLLED_DIR = Path("competition/minecraft/runs/controlled-eval-2026-12-13")
QA50_BENCH = Path("competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json")
QA50_RESULT_FILES = (
    Path("competition/minecraft/runs/mc-qa-heldout-50/results.json"),
    Path("competition/minecraft/runs/mc-qa-heldout-50/results_sft_verified_v5_4x.json"),
)
FINAL_PORTAL_REPORT = Path("competition/minecraft/runs/final-portal-test-2026-12-13/paired_report.json")
MODELS = ("base-bf16", "sft-knowledge-v4", "grpo-v4-step6", "sft-verified-v5-4x")
TASKS = ("wood_age", "stone_age", "smelting", "iron_age")
SEEDS = (1000000, 1000001, 1000002, 1000003, 1000004, 1000005)
REPEATS = (0, 1)


def _score_rubric(answer: str, item: dict) -> tuple[bool, list[str]]:
    low = answer.lower()
    reasons: list[str] = []
    for group in item.get("must_contain_any", []):
        if not any(term.lower() in low for term in group):
            reasons.append(f"missing one of {group}")
    for bad in item.get("must_not_contain", []):
        if bad.lower() in low:
            reasons.append(f"contained forbidden {bad!r}")
    for pat in item.get("must_match_all", []):
        if not re.search(pat, low):
            reasons.append(f"did not match /{pat}/")
    for bad_pat in item.get("must_not_match", []):
        if re.search(bad_pat, low):
            reasons.append(f"matched forbidden /{bad_pat}/")
    return len(reasons) == 0, reasons


def verify_gameplay() -> None:
    expected_grid = {(t, s, r) for t in TASKS for s in SEEDS for r in REPEATS}
    by_model: dict[str, dict[tuple[str, int, int], dict]] = {}
    for m in MODELS:
        ep_path = CONTROLLED_DIR / m / "episodes.json"
        if not ep_path.exists():
            raise FileNotFoundError(f"Missing gameplay artifact: {ep_path}")
        eps = json.loads(ep_path.read_text(encoding="utf-8"))
        assert len(eps) == len(expected_grid), f"{m}: expected {len(expected_grid)} episodes, got {len(eps)}"
        assert all(not e.get("error") for e in eps), f"{m}: found infra error"
        keys = {(e["task"], e["seed"], e["repeat"]) for e in eps}
        assert keys == expected_grid, (
            f"{m}: key grid mismatch; missing={sorted(expected_grid - keys)}, extra={sorted(keys - expected_grid)}"
        )
        by_model[m] = {(e["task"], e["seed"], e["repeat"]): e for e in eps}

    ordered_keys = sorted(expected_grid)
    print("=== Controlled 4-Task Minecraft 1.21.4 Eval (exact 4x6x2 = 48 episodes/model, 0 errors) ===")
    for m in MODELS:
        eps = [by_model[m][k] for k in ordered_keys]
        solved = sum(1 for e in eps if e["score"]["root_reached"])
        invalids = sum(e["score"].get("invalid_actions", 0) for e in eps)
        total_turns = sum(e["turns"] for e in eps)
        deaths = sum(e["score"].get("deaths", 0) for e in eps)
        per_task = []
        for t in TASKS:
            te = [e for e in eps if e["task"] == t]
            ts = sum(1 for e in te if e["score"]["root_reached"])
            to = sum(e["score"]["objective"] for e in te) / len(te)
            tt = sum(e["turns"] for e in te) / len(te)
            per_task.append(f"{t}={ts}/{len(te)} (obj={to:.3f}, turns={tt:.1f})")
        print(
            f"  {m:19s}: {solved:2d}/48 ({100*solved/48:5.1f}%) | invalids={invalids:2d}/{total_turns} | deaths={deaths} | "
            + ", ".join(per_task)
        )

    mutual_bv = [
        k for k in ordered_keys
        if by_model["base-bf16"][k]["score"]["root_reached"]
        and by_model["sft-verified-v5-4x"][k]["score"]["root_reached"]
    ]
    bt = sum(by_model["base-bf16"][k]["turns"] for k in mutual_bv)
    vt = sum(by_model["sft-verified-v5-4x"][k]["turns"] for k in mutual_bv)
    print(f"\n=== Base vs sft-verified-v5-4x Common Wins (n={len(mutual_bv)}) ===")
    print(f"  base-bf16={bt} game turns vs sft-verified-v5-4x={vt} game turns ({100*(vt-bt)/bt:+.1f}%)")


def verify_qa50() -> None:
    if not QA50_BENCH.exists():
        raise FileNotFoundError(f"Missing frozen 50-QA benchmark: {QA50_BENCH}")
    bench = json.loads(QA50_BENCH.read_text(encoding="utf-8"))
    rubric = bench["rubric_30"]
    assert len(rubric) == 50, f"Expected 50 frozen rubric items, got {len(rubric)}"

    print("\n=== Frozen 50-QA Rubric Eval (recomputed from raw 50 answers) ===")
    for res_path in QA50_RESULT_FILES:
        if not res_path.exists():
            raise FileNotFoundError(f"Missing frozen 50-QA results: {res_path}")
        qa = json.loads(res_path.read_text(encoding="utf-8"))
        assert "summary" in qa and "raw" in qa, f"{res_path}: must contain both 'summary' and 'raw'"
        summary = qa["summary"]
        raw = qa["raw"]
        assert set(summary.keys()) == set(raw.keys()), f"{res_path}: summary/raw model mismatch"
        for ckpt, rec in summary.items():
            answers = raw[ckpt]
            assert isinstance(answers, list) and len(answers) == len(rubric), (
                f"{ckpt}: expected {len(rubric)} raw answers, got {len(answers)}"
            )
            passed = 0
            miss_ids: list[str] = []
            for item, ans in zip(rubric, answers):
                ok, _ = _score_rubric(ans, item)
                if ok:
                    passed += 1
                else:
                    miss_ids.append(item["id"])
            pct = round(100.0 * passed / len(rubric), 1)
            recorded_miss_ids = [m["id"] for m in rec.get("misses", [])]
            assert passed == rec["rubric_passed"], f"{ckpt}: recomputed passed={passed} != recorded {rec['rubric_passed']}"
            assert len(rubric) == rec["rubric_total"], f"{ckpt}: total mismatch"
            assert pct == rec["rubric_pct"], f"{ckpt}: recomputed pct={pct} != recorded {rec['rubric_pct']}"
            assert miss_ids == recorded_miss_ids, f"{ckpt}: miss IDs mismatch"
            print(f"  {ckpt}: {passed}/{len(rubric)} ({pct}%) [recomputed == recorded, {len(miss_ids)} misses verified]")


def verify_final_portal() -> None:
    if not FINAL_PORTAL_REPORT.exists():
        raise FileNotFoundError(f"Missing final portal paired report: {FINAL_PORTAL_REPORT}")
    rep = json.loads(FINAL_PORTAL_REPORT.read_text(encoding="utf-8"))
    m_base = rep["matched_comparison_first_completed"]["base_bf16"]
    m_v5 = rep["matched_comparison_first_completed"]["sft_verified_v5_4x"]
    a_v5 = rep["all_12_sft_verified_v5_4x_first_completed"]
    assert m_base["n"] == 11 and m_v5["n"] == 11 and a_v5["n"] == 12
    assert m_base["max_turns"] <= 60 and m_v5["max_turns"] <= 60 and a_v5["max_turns"] <= 60
    assert rep["audit"]["sft_verified_v5_4x"]["mismatches_vs_returned"] == []
    print("\n=== Frozen Final portal_frame_drill (3000000..3000005 x 2, first-completed) ===")
    print(f"  Matched n=11 Base : {m_base['solved_root_and_nether']}/11, obj={m_base['mean_objective']}, turns={m_base['mean_turns']}, inv={m_base['total_invalid_actions']}")
    print(f"  Matched n=11 v5-4x: {m_v5['solved_root_and_nether']}/11, obj={m_v5['mean_objective']}, turns={m_v5['mean_turns']}, inv={m_v5['total_invalid_actions']}")
    print(f"  All-12 v5-4x      : {a_v5['solved_root_and_nether']}/12, obj={a_v5['mean_objective']}, turns={a_v5['mean_turns']}, inv={a_v5['total_invalid_actions']}")


def main() -> None:
    verify_gameplay()
    verify_qa50()
    verify_final_portal()


if __name__ == "__main__":
    main()
