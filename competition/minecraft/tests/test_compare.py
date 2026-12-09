"""Tests for the compare command: pooled runs, deltas against the baseline, and refusals."""

import json
import tempfile
import unittest
from pathlib import Path

from agent import compare


def _summary(model: str, solved: tuple[int, int], objective: tuple[float, float]) -> dict:
    """One eval summary in the shape agent.evaluate writes. stone_age and iron_age hold 12 episodes each."""
    tasks = {
        "stone_age": {
            "episodes": 12, "solved": solved[0], "success_rate": solved[0] / 12, "mean_objective": objective[0],
            "mean_turns": 12.0, "mean_deaths": 0.5,
        },
        "iron_age": {
            "episodes": 12, "solved": solved[1], "success_rate": solved[1] / 12, "mean_objective": objective[1],
            "mean_turns": 14.0, "mean_deaths": 1.5,
        },
    }
    solved_total = sum(stats["solved"] for stats in tasks.values())
    return {
        "model": model,
        "tasks": ["stone_age", "iron_age"],
        "seeds": [1_000_000, 1_000_001, 1_000_002],
        "repeats": 3,
        "reasoning_effort": "low",
        "temperature": 1.0,
        "overall": {
            "episodes": 24,
            "solved": solved_total,
            "success_rate": solved_total / 24,
            "mean_objective": sum(stats["mean_objective"] for stats in tasks.values()) / 2,
            "mean_turns": 13.0,
            "mean_deaths": 1.0,
        },
        "tasks": tasks,
    }


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.baseline = Path(self.tmp.name) / "base"
        self.trained = Path(self.tmp.name) / "trained"
        for directory, summary in (
            (self.baseline, _summary("gpt-oss-20b", solved=(3, 3), objective=(0.25, 0.375))),
            (self.trained, _summary("gpt-oss-20b-trained", solved=(9, 3), objective=(0.6, 0.375))),
        ):
            directory.mkdir(parents=True)
            (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *argv: str) -> Path:
        out = Path(self.tmp.name) / "compare"
        compare.main([*argv, "--out", str(out)])
        return out

    def test_comparison_pools_runs_and_deltas(self):
        out = self._run(f"baseline={self.baseline}", f"trained={self.trained}", "--baseline-label", "baseline")
        comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(comparison["baseline"], "baseline")
        self.assertEqual(list(comparison["runs"]), ["baseline", "trained"])
        self.assertEqual(comparison["deltas"]["overall"]["trained"], {"success_rate": 0.25, "mean_objective": 0.175})
        self.assertEqual(comparison["deltas"]["stone_age"]["trained"], {"success_rate": 0.5, "mean_objective": 0.35})
        self.assertEqual(comparison["deltas"]["iron_age"]["trained"], {"success_rate": 0.0, "mean_objective": 0.0})
        self.assertNotIn("baseline", comparison["deltas"]["overall"])
        markdown = (out / "comparison.md").read_text(encoding="utf-8")
        self.assertIn("Baseline `baseline`", markdown)
        self.assertIn("summary.json", markdown)
        self.assertIn("| overall | 6 | 12 |", markdown)
        self.assertIn("| overall | 0.250 | 0.500 | +0.250 |", markdown)

    def test_baseline_defaults_to_the_first_label(self):
        out = self._run(f"baseline={self.baseline}", f"trained={self.trained}")
        comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(comparison["baseline"], "baseline")
        self.assertIn("| Δ vs baseline |", (out / "comparison.md").read_text(encoding="utf-8"))

    def test_missing_summary_exits_naming_the_file(self):
        (self.baseline / "summary.json").unlink()
        with self.assertRaises(SystemExit) as raised:
            self._run(f"baseline={self.baseline}", f"trained={self.trained}")
        self.assertIn(str((self.baseline / "summary.json").resolve()), str(raised.exception))

    def test_fewer_than_two_runs_is_refused(self):
        with self.assertRaises(SystemExit) as raised:
            self._run(f"baseline={self.baseline}")
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
