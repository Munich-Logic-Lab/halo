"""Offline unit tests for verify_controlled_results.py (positive + negative missing-as-loss checks)."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # competition/minecraft
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from halo_env import verify_controlled_results as vcr


class VerifyControlledResultsTests(unittest.TestCase):
    def test_live_committed_artifacts_pass_all_checks(self) -> None:
        vcr.verify_gameplay()
        qa = vcr.verify_qa50()
        final_rep = vcr.verify_final_portal()
        greedy = vcr.verify_greedy_confirmation()
        vcr.verify_project_page(greedy, final_rep, qa)

    def test_negative_rejects_treating_interrupted_baseline_as_matched_loss(self) -> None:
        rep = json.loads(vcr.GREEDY_CONFIRM_REPORT.read_text(encoding="utf-8"))
        v5_eps = json.loads(vcr.GREEDY_CONFIRM_V5_EPS.read_text(encoding="utf-8"))

        # Corrupt report: treat interrupted seed 4000001 as a completed 0.0 baseline loss
        bad_rep = copy.deepcopy(rep)
        bad_rep["matched_completed_seeds"] = sorted(bad_rep["matched_completed_seeds"] + [4000001])
        bad_rep["matched_comparison"]["base_bf16"]["n"] = 5
        bad_rep["matched_comparison"]["sft_verified_v5_4x"]["n"] = 5
        bad_rep["matched_comparison"]["sft_verified_v5_4x"]["solved_root_and_nether"] = 3

        with self.assertRaises(AssertionError):
            vcr.check_greedy_confirmation_data(bad_rep, v5_eps)

    def test_negative_rejects_missing_null_baseline_in_matched_seeds(self) -> None:
        rep = json.loads(vcr.GREEDY_CONFIRM_REPORT.read_text(encoding="utf-8"))
        v5_eps = json.loads(vcr.GREEDY_CONFIRM_V5_EPS.read_text(encoding="utf-8"))

        bad_rep = copy.deepcopy(rep)
        bad_rep["incomplete_base_traces_at_early_stop"].pop("4000001", None)
        bad_rep["paired_per_seed"]["4000001"]["base_bf16"] = None
        bad_rep["matched_completed_seeds"] = sorted(bad_rep["matched_completed_seeds"] + [4000001])

        with self.assertRaises(AssertionError):
            vcr.check_greedy_confirmation_data(bad_rep, v5_eps)

    def test_negative_rejects_project_page_disagreement_on_interrupted_seed(self) -> None:
        qa = vcr.verify_qa50()
        final_rep = vcr.verify_final_portal()
        greedy = vcr.verify_greedy_confirmation()
        page = json.loads(vcr.PROJECT_PAGE_RESULTS.read_text(encoding="utf-8"))

        bad_page = copy.deepcopy(page)
        # Wrongly treat interrupted seed 4000001 as a matched V5 win (3/5 or 3/6)
        bad_page["confirmation"]["matched"]["v5"] = [4000000, 4000001, 4000005]
        with self.assertRaises(AssertionError):
            vcr.check_project_page_data(bad_page, greedy, final_rep, qa)


if __name__ == "__main__":
    unittest.main()
