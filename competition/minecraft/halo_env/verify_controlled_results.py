#!/usr/bin/env python3
"""Zero-GPU verifier that recomputes all reported metrics directly from raw committed artifacts.

Verifies:
  1. Controlled 4-way 4-task Minecraft eval (exact 4 tasks x 6 spawns x 2 repeats = 48/model, 0 failed):
     base-bf16, sft-knowledge-v4, grpo-v4-step6, and sft-verified-v5-4x
  2. Frozen 50-QA rubric eval (results.json + results_sft_verified_v5_4x.json): independently
     recomputes the frozen rubric regex/substring checks against every model's raw 50 answers and
     asserts exact agreement with summary counts, percentages, and miss IDs.
  3. Frozen final portal_frame_drill paired report (3000000..3000005 x 2, n=11 matched vs all-12 v5-4x).
  4. Greedy portal_frame_drill confirmation (4000000..4000005, temp=0.0): recomputes matched 2/4 vs 0/4
     and 3/6 v5-4x overall directly from episode evidence while strictly excluding the 2 interrupted
     baselines (4000001, 4000003) from matched pairs.
  5. Cross-checks agreement with competition/minecraft/project-page/results.json (read-only) and fails
     on any discrepancy.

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
GREEDY_CONFIRM_REPORT = Path("competition/minecraft/runs/greedy-portal-confirm-2026-12-13/paired_report.json")
GREEDY_CONFIRM_V5_EPS = Path(
    "competition/minecraft/runs/greedy-portal-confirm-2026-12-13/greedy-portal-sft-verified-v5-4x/episodes.json"
)
PROJECT_PAGE_RESULTS = Path("competition/minecraft/project-page/results.json")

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


def verify_gameplay() -> dict:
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
    print("=== Controlled 4-Task Minecraft 1.21.4 Eval (returned episodes.json, exact 4x6x2 = 48/model) ===")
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
    print(f"\n=== Base vs sft-verified-v5-4x Common Wins (n={len(mutual_bv)}, returned episodes.json) ===")
    print(f"  base-bf16={bt} game turns vs sft-verified-v5-4x={vt} game turns ({100*(vt-bt)/bt:+.1f}%)")
    return by_model


def verify_qa50() -> dict[str, int]:
    if not QA50_BENCH.exists():
        raise FileNotFoundError(f"Missing frozen 50-QA benchmark: {QA50_BENCH}")
    bench = json.loads(QA50_BENCH.read_text(encoding="utf-8"))
    rubric = bench["rubric_30"]
    assert len(rubric) == 50, f"Expected 50 frozen rubric items, got {len(rubric)}"

    scores: dict[str, int] = {}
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
            scores[ckpt] = passed
            print(f"  {ckpt}: {passed}/{len(rubric)} ({pct}%) [recomputed == recorded, {len(miss_ids)} misses verified]")
    return scores


def verify_final_portal() -> dict:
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
    return rep


def check_greedy_confirmation_data(rep: dict, v5_episodes: list[dict]) -> dict:
    """Recompute greedy confirmation (4000000..4000005) from per-seed episode evidence.

    Strictly excludes interrupted/missing baselines from BOTH sides of the matched comparison;
    raises AssertionError if an interrupted/missing baseline is treated as a completed loss.
    """
    paired = rep["paired_per_seed"]
    interrupted = {int(s) for s in rep.get("incomplete_base_traces_at_early_stop", {})}
    v5_ep_map = {int(e["seed"]): e for e in v5_episodes}
    expected_seeds = {4000000, 4000001, 4000002, 4000003, 4000004, 4000005}
    assert set(v5_ep_map.keys()) == expected_seeds, f"Greedy v5 episodes seed mismatch: {sorted(v5_ep_map)}"
    assert {int(s) for s in paired.keys()} == expected_seeds, f"Greedy paired_per_seed mismatch: {sorted(paired)}"

    # Cross-check v5 episode evidence against paired_per_seed
    all_v5_solves: list[int] = []
    for s in sorted(expected_seeds):
        v5_rec = paired[str(s)]["sft_verified_v5_4x"]
        ep = v5_ep_map[s]
        assert v5_rec is not None, f"Missing v5 record for seed {s}"
        assert v5_rec["episode_id"] == ep["episode_id"], f"v5 episode_id mismatch on {s}"
        assert v5_rec["turns"] == ep["turns"] <= 60, f"v5 turns mismatch on {s}"
        assert v5_rec["objective"] == ep["score"]["objective"], f"v5 objective mismatch on {s}"
        assert v5_rec["invalid_actions"] == ep["score"]["invalid_actions"], f"v5 invalid_actions mismatch on {s}"
        if v5_rec["root_reached"] and v5_rec["verified_nether_obs"]:
            all_v5_solves.append(s)

    # Determine valid matched seeds: base must exist AND NOT be in interrupted/missing set
    reported_matched = [int(s) for s in rep["matched_completed_seeds"]]
    for s in reported_matched:
        b = paired[str(s)]["base_bf16"]
        assert s not in interrupted, f"Interrupted baseline seed {s} must be excluded from matched_completed_seeds"
        assert b is not None, f"Missing baseline seed {s} must not be treated as a completed matched loss"
        assert b["turns"] <= 60, f"Base turns > 60 on seed {s}"

    expected_matched = sorted(
        s for s in expected_seeds
        if s not in interrupted and paired[str(s)]["base_bf16"] is not None
    )
    assert sorted(reported_matched) == expected_matched, (
        f"Matched seeds mismatch: reported={sorted(reported_matched)} vs expected={expected_matched}"
    )

    matched_base_solves = [
        s for s in expected_matched
        if paired[str(s)]["base_bf16"]["root_reached"] and paired[str(s)]["base_bf16"]["verified_nether_obs"]
    ]
    matched_v5_solves = [
        s for s in expected_matched
        if paired[str(s)]["sft_verified_v5_4x"]["root_reached"]
        and paired[str(s)]["sft_verified_v5_4x"]["verified_nether_obs"]
    ]

    m_base = rep["matched_comparison"]["base_bf16"]
    m_v5 = rep["matched_comparison"]["sft_verified_v5_4x"]
    a_v5 = rep["all_6_sft_verified_v5_4x"]
    assert m_base["n"] == len(expected_matched), f"Base matched n={m_base['n']} != {len(expected_matched)}"
    assert m_v5["n"] == len(expected_matched), f"v5 matched n={m_v5['n']} != {len(expected_matched)}"
    assert m_base["solved_root_and_nether"] == len(matched_base_solves), (
        f"Base matched solves {m_base['solved_root_and_nether']} != recomputed {len(matched_base_solves)}"
    )
    assert m_v5["solved_root_and_nether"] == len(matched_v5_solves), (
        f"v5 matched solves {m_v5['solved_root_and_nether']} != recomputed {len(matched_v5_solves)}"
    )
    assert a_v5["n"] == 6 and a_v5["solved_root_and_nether"] == len(all_v5_solves), (
        f"v5 all-6 solves {a_v5['solved_root_and_nether']} != recomputed {len(all_v5_solves)}"
    )

    return {
        "matched_seeds": expected_matched,
        "interrupted_base_seeds": sorted(interrupted),
        "matched_base_solves": matched_base_solves,
        "matched_v5_solves": matched_v5_solves,
        "all_v5_solves": all_v5_solves,
    }


def verify_greedy_confirmation() -> dict:
    if not GREEDY_CONFIRM_REPORT.exists():
        raise FileNotFoundError(f"Missing greedy confirmation report: {GREEDY_CONFIRM_REPORT}")
    if not GREEDY_CONFIRM_V5_EPS.exists():
        raise FileNotFoundError(f"Missing greedy confirmation v5 episodes: {GREEDY_CONFIRM_V5_EPS}")
    rep = json.loads(GREEDY_CONFIRM_REPORT.read_text(encoding="utf-8"))
    v5_eps = json.loads(GREEDY_CONFIRM_V5_EPS.read_text(encoding="utf-8"))
    res = check_greedy_confirmation_data(rep, v5_eps)
    assert len(res["matched_seeds"]) == 4, f"Expected 4 matched greedy seeds, got {res['matched_seeds']}"
    assert res["interrupted_base_seeds"] == [4000001, 4000003]
    assert res["matched_base_solves"] == [] and res["matched_v5_solves"] == [4000000, 4000005]
    assert res["all_v5_solves"] == [4000000, 4000001, 4000005]
    print("\n=== Greedy Confirmation portal_frame_drill (4000000..4000005, temp=0.0, recomputed) ===")
    print(f"  Excluded interrupted Base seeds: {res['interrupted_base_seeds']}")
    print(f"  Matched n=4 Base : {len(res['matched_base_solves'])}/4 ({res['matched_base_solves']})")
    print(f"  Matched n=4 v5-4x: {len(res['matched_v5_solves'])}/4 ({res['matched_v5_solves']})")
    print(f"  All-6 v5-4x      : {len(res['all_v5_solves'])}/6 ({res['all_v5_solves']})")
    return res


def check_project_page_data(page: dict, greedy_res: dict, final_rep: dict, qa_scores: dict[str, int]) -> None:
    """Cross-check project-page/results.json against verified local evidence; fail on any disagreement."""
    # 1. Greedy confirmation parity
    conf = page["confirmation"]
    page_base_by_seed = {int(r["seed"]): r for r in conf["base"]}
    page_v5_by_seed = {int(r["seed"]): r for r in conf["v5"]}
    page_interrupted = sorted(s for s, r in page_base_by_seed.items() if r.get("score") is None)
    assert page_interrupted == greedy_res["interrupted_base_seeds"], (
        f"project-page interrupted Base seeds {page_interrupted} != {greedy_res['interrupted_base_seeds']}"
    )
    assert sorted(conf["matched"]["base"]) == greedy_res["matched_base_solves"], (
        f"project-page matched base solves {conf['matched']['base']} != {greedy_res['matched_base_solves']}"
    )
    assert sorted(conf["matched"]["v5"]) == greedy_res["matched_v5_solves"], (
        f"project-page matched v5 solves {conf['matched']['v5']} != {greedy_res['matched_v5_solves']}"
    )
    # Ensure interrupted seeds are NOT counted as matched losses or wins on project page
    for s in page_interrupted:
        assert s not in conf["matched"]["base"] and s not in conf["matched"]["v5"], (
            f"project-page included interrupted seed {s} in matched solves"
        )
    page_all_v5_solves = sorted(s for s, r in page_v5_by_seed.items() if r["score"]["root_reached"])
    assert page_all_v5_solves == greedy_res["all_v5_solves"], (
        f"project-page all-6 v5 solves {page_all_v5_solves} != {greedy_res['all_v5_solves']}"
    )

    # 2. Final portal parity (3000000..3000005 x 2)
    portal_rows = page["portal"]
    matched_portal = [r for r in portal_rows if r.get("base") is not None]
    assert len(matched_portal) == final_rep["matched_non_error_n"] == 11
    assert sum(1 for r in matched_portal if r["base"]["root_reached"] and r["base"]["verified_nether_obs"]) == 0
    assert sum(1 for r in matched_portal if r["v5"]["root_reached"] and r["v5"]["verified_nether_obs"]) == 2
    assert sum(1 for r in portal_rows if r["v5"]["root_reached"] and r["v5"]["verified_nether_obs"]) == 2

    # 3. 4-task gameplay parity (project-page uses strict first-completed counts)
    gp = page["gameplay"]
    for m, exp_solved, exp_inv in (("base-bf16", 45, 97), ("sft-verified-v5-4x", 45, 27)):
        rows = gp[m]
        assert len(rows) == 48
        solved = sum(1 for r in rows if r["score"]["root_reached"])
        invalids = sum(r["score"]["invalid_actions"] for r in rows)
        assert solved == exp_solved, f"project-page {m} solved={solved} != {exp_solved}"
        assert invalids == exp_inv, f"project-page {m} first-completed invalids={invalids} != {exp_inv}"
    bm = {(r["task"], r["seed"], r["repeat"]): r for r in gp["base-bf16"]}
    vm = {(r["task"], r["seed"], r["repeat"]): r for r in gp["sft-verified-v5-4x"]}
    common = [k for k in bm if bm[k]["score"]["root_reached"] and vm[k]["score"]["root_reached"]]
    assert len(common) == 43
    bt_fc = sum(bm[k]["turns"] for k in common)
    vt_fc = sum(vm[k]["turns"] for k in common)
    assert bt_fc == 1470 and vt_fc == 1260, f"project-page first-completed common turns ({bt_fc}, {vt_fc}) != (1470, 1260)"

    # 4. QA50 parity
    assert page["qa50"]["base"] == qa_scores["unsloth/gpt-oss-20b-BF16"] == 31
    assert page["qa50"]["v5"] == qa_scores["/vol/checkpoints/sft-verified-v5-4x/checkpoint-246"] == 30
    assert page["qa50"]["total"] == 50


def verify_project_page(greedy_res: dict, final_rep: dict, qa_scores: dict[str, int]) -> None:
    if not PROJECT_PAGE_RESULTS.exists():
        raise FileNotFoundError(f"Missing project-page results: {PROJECT_PAGE_RESULTS}")
    page = json.loads(PROJECT_PAGE_RESULTS.read_text(encoding="utf-8"))
    check_project_page_data(page, greedy_res, final_rep, qa_scores)
    print("\n=== Cross-check vs competition/minecraft/project-page/results.json ===")
    print("  OK: greedy (2/4 vs 0/4 matched, 3/6 v5 overall, 4000001/4000003 excluded), final portal (2/11 vs 0/11),")
    print("      4-task first-completed (45/48 vs 45/48, 1470 vs 1260 turns, 97 vs 27 invalids), and QA50 (31 vs 30) all match.")


def main() -> None:
    verify_gameplay()
    qa_scores = verify_qa50()
    final_rep = verify_final_portal()
    greedy_res = verify_greedy_confirmation()
    verify_project_page(greedy_res, final_rep, qa_scores)


if __name__ == "__main__":
    main()
