"""Tests for the SFT warm-start dataset: which logged turns become rows, and the history each row shows."""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from agent.llm_client import LLMClientBase, LLMReply, ToolCall
from agent.loop import AgentConfig, run_episode
from halo_env import build_sft_dataset
from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.backends.fake import FakeBackend
from mcgame.client import GameClient
from mcgame.history import OMITTED_SUFFIX
from mcgame.server import build_server
from mcgame.service import GameService


class _ScriptedLLM(LLMClientBase):
    """Replies in order; `None` is a reply with no tool call. Each reply's reasoning names its index."""

    def __init__(self, calls):
        self._replies = [
            LLMReply(reasoning=f"r{index}")
            if call is None
            else LLMReply(
                reasoning=f"r{index}",
                tool_calls=[ToolCall(id=f"c{index}", name=call[0], raw_arguments=json.dumps(call[1]))],
            )
            for index, call in enumerate(calls)
        ]

    def chat(self, messages, tools):
        return self._replies.pop(0) if self._replies else LLMReply(content="no more")


_SOLVED = [
    ("mine", {"block": "stone"}),  # fails without a pickaxe: history only
    ("plan", {"parent": "g.9", "subgoals": [{"text": "a"}]}),  # refused by the game: history, as an error
    None,  # no tool call: left out with its nudge
    ("mine", {"block": "oak_log", "count": 1}),
    ("craft", {"item": "oak_planks", "count": 4}),
    ("craft", {"item": "stick", "count": 4}),
    ("mine", {"block": "oak_log", "count": 1}),
    ("craft", {"item": "oak_planks", "count": 4}),
    ("craft", {"item": "wooden_pickaxe"}),
]
# Logs and planks are new milestones; the crafting table after them is not, so it is past the progress cut.
_UNSOLVED = [
    ("mine", {"block": "oak_log", "count": 2}),
    ("craft", {"item": "oak_planks", "count": 8}),
    ("craft", {"item": "crafting_table"}),
]


class SftDatasetTests(unittest.TestCase):
    def setUp(self):
        self.server = build_server(GameService(FakeBackend()), "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = GameClient(f"http://127.0.0.1:{self.server.server_address[1]}")
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self.tmp.name) / "logs"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _play(self, calls, seed, max_turns=20):
        config = AgentConfig(
            task="wood_age", seed=seed, max_turns=max_turns, history_turns=0, keep_last_observations=0
        )
        result = run_episode(self.client, _ScriptedLLM(calls), config, log_dir=self.logs)
        sft_row = json.loads(result.sft_log_path.read_text())
        steps = [json.loads(line) for line in result.steps_log_path.read_text().splitlines()]
        return sft_row, steps

    def test_solved_episode_keeps_its_working_turns_with_their_reasoning(self):
        rows = build_sft_dataset.episode_rows(*self._play(_SOLVED, seed=1), keep_last_observations=1)
        self.assertEqual([row["step"] for row in rows], [3, 4, 5, 6, 7, 8])
        last = rows[-1]["prompt"]
        target = last[-1]
        self.assertEqual(target["content"], "r8")
        self.assertEqual(target["tool_calls"][0]["function"]["name"], "craft")
        history = last[:-1]
        self.assertFalse(any(m["role"] == "user" and "Call exactly one tool" in m["content"] for m in history))
        self.assertFalse(any(m["role"] == "assistant" and not m.get("tool_calls") for m in history))
        replies = [m["content"] for m in history if m["role"] == "tool"]
        self.assertEqual(len(replies), 7)  # the failed mine, the refused plan, and five working turns
        self.assertTrue(replies[1].startswith("Error: "))
        self.assertTrue(all(reply.endswith(OMITTED_SUFFIX) for reply in replies[:-1]))
        self.assertIn("inventory:", replies[-1])
        self.assertTrue(all(m.get("content") == "" for m in history if m["role"] == "assistant"))
        self.assertEqual(rows[0]["reasoning_effort"], "low")

    def test_unsolved_episode_keeps_only_the_turns_up_to_its_last_milestone(self):
        rows = build_sft_dataset.episode_rows(*self._play(_UNSOLVED, seed=2, max_turns=3), keep_last_observations=3)
        self.assertEqual([row["step"] for row in rows], [0, 1])

    def test_waits_and_goal_churn_are_not_kept(self):
        plans = [("plan", {"parent": "g", "subgoals": [{"text": f"step {n}"}]}) for n in range(5)]
        calls = [("wait", {"seconds": 5}), *plans, *_SOLVED[3:]]
        rows = build_sft_dataset.episode_rows(*self._play(calls, seed=4), keep_last_observations=3)
        kept = [row["prompt"][-1]["tool_calls"][0]["function"]["name"] for row in rows]
        self.assertNotIn("wait", kept)
        self.assertEqual(kept.count("plan"), build_sft_dataset.MAX_GOAL_EDITS)
        self.assertEqual(kept[-1], "craft")

    def test_an_episode_that_ends_without_a_call_still_lines_up(self):
        # Three replies without a call end the episode; the loop logs the first two as steps and not the third.
        rows = build_sft_dataset.episode_rows(
            *self._play([("mine", {"block": "oak_log", "count": 1}), None, None, None], seed=3),
            keep_last_observations=3,
        )
        self.assertEqual([row["step"] for row in rows], [0])

    def test_served_reasoning_loses_its_channel_words_and_nothing_else(self):
        clean = build_sft_dataset.clean_reasoning
        self.assertEqual(clean("analysisNeed logs first.assistant"), "Need logs first.")
        self.assertEqual(clean("We need logs first."), "We need logs first.")
        self.assertEqual(clean("analysis of the map says go north"), "analysis of the map says go north")

    def test_a_log_cut_off_mid_write_is_skipped_and_the_rest_build(self):
        self._play(_SOLVED, seed=1)
        self._play(_SOLVED, seed=2)
        path = next(self.logs.rglob("*seed2_*.sft.jsonl"))
        path.write_text(path.read_text()[:500])
        out = Path(self.tmp.name) / "out"
        argv = [
            "build",
            "--logs",
            str(self.logs),
            "--out",
            str(out),
            "--keep-last-observations",
            "3",
            "--test-fraction",
            "0",
        ]
        with mock.patch.object(sys, "argv", argv), self.assertLogs(build_sft_dataset.logger, "WARNING") as logs:
            build_sft_dataset.main()
        self.assertEqual(len((out / "train.jsonl").read_text().splitlines()), 6)
        self.assertIn("1 episodes skipped", logs.output[0])

    def test_test_seed_logs_are_refused(self):
        self._play(_UNSOLVED, seed=TEST_SEED_OFFSET, max_turns=1)
        argv = [
            "build",
            "--logs",
            str(self.logs),
            "--out",
            str(Path(self.tmp.name) / "out"),
            "--keep-last-observations",
            "3",
        ]
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "test seed"):
            build_sft_dataset.main()

    def test_main_writes_train_and_held_out_rows(self):
        for seed in range(4):
            self._play(_SOLVED, seed=seed)
        out = Path(self.tmp.name) / "out"
        argv = ["build", "--logs", str(self.logs), "--out", str(out), "--keep-last-observations", "3",
                "--test-fraction", "0.25"]  # fmt: skip
        with mock.patch.object(sys, "argv", argv):
            build_sft_dataset.main()
        train = (out / "train.jsonl").read_text().splitlines()
        test = (out / "test.jsonl").read_text().splitlines()
        self.assertEqual((len(train), len(test)), (18, 6))
        self.assertFalse({json.loads(r)["episode_id"] for r in train} & {json.loads(r)["episode_id"] for r in test})


if __name__ == "__main__":
    unittest.main()
