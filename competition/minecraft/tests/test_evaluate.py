"""Tests for the eval command: the fixed set runs end to end against a stand-in model server and is summarized."""

import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from agent import evaluate
from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.backends.fake import FakeBackend
from mcgame.server import build_server
from mcgame.service import GameService
from stand_in_model import StandInModel


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.game = build_server(GameService(FakeBackend()), "127.0.0.1", 0)
        self.model = ThreadingHTTPServer(("127.0.0.1", 0), StandInModel)
        for server in (self.game, self.model):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        StandInModel.seen_bodies = []

    def tearDown(self):
        for server in (self.game, self.model):
            server.shutdown()
            server.server_close()
        self.tmp.cleanup()

    def test_fixed_set_runs_and_is_summarized(self):
        out = Path(self.tmp.name) / "eval"
        argv = [
            "evaluate", "--game-url", f"http://127.0.0.1:{self.game.server_address[1]}",
            "--llm-url", f"http://127.0.0.1:{self.model.server_address[1]}/v1", "--model", "stand-in",
            "--tasks", "stone_age", "--seeds", "2", "--repeats", "2", "--workers", "2", "--out", str(out),
        ]  # fmt: skip
        with mock.patch.object(sys, "argv", argv):
            evaluate.main()
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["seeds"], [TEST_SEED_OFFSET, TEST_SEED_OFFSET + 1])
        self.assertEqual(summary["overall"]["episodes"], 4)
        self.assertEqual(summary["tasks"]["stone_age"]["solved"], 4)
        self.assertEqual(summary["per_repeat"]["r1"]["overall"]["episodes"], 2)
        self.assertEqual(len(list((out / "logs" / "r0").glob("*.steps.jsonl"))), 2)
        self.assertIn('"label": "stand-in r1"', (out / "runs.html").read_text())
        sent = StandInModel.seen_bodies[0]
        self.assertEqual(sent["stop"], ["<|call|>"])
        self.assertEqual(sent["reasoning_effort"], "low")
        self.assertNotIn("reasoning", sent)
        self.assertNotIn("history_turns", sent)
        self.assertIn(sent["seed"], (0, 1))


if __name__ == "__main__":
    unittest.main()
