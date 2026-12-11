"""Tests for the collect command: a plan plays on train seeds, a rerun resumes, and the request fits the endpoint."""

import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from http.server import ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest import mock

from agent import collect
from agent.loop import NO_TOOL_NUDGE
from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.backends.fake import FakeBackend
from mcgame.server import build_server
from mcgame.service import GameService
from stand_in_model import STONE_AGE_SCRIPT, StandInModel


class _HesitantModel(StandInModel):
    """Writes each turn's action as text three times, with no tool call, before it calls the tool."""

    def reply(self, body: dict) -> dict:
        messages = body["messages"]
        nudges = 0
        while messages[-1 - 2 * nudges] == {"role": "user", "content": NO_TOOL_NUDGE}:
            nudges += 1
        if nudges >= 3:
            return super().reply(body)
        return {"choices": [{"message": {"role": "assistant", "content": "**Action:** mine some logs."}}]}


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.game = build_server(GameService(FakeBackend()), "127.0.0.1", 0)
        self.model = ThreadingHTTPServer(("127.0.0.1", 0), StandInModel)
        for server in (self.game, self.model):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "collect"
        StandInModel.seen_bodies = []

    def tearDown(self):
        for server in (self.game, self.model):
            server.shutdown()
            server.server_close()
        self.tmp.cleanup()

    def _collect(self, *extra: str) -> None:
        argv = [
            "collect", "--game-url", f"http://127.0.0.1:{self.game.server_address[1]}",
            "--llm-url", f"http://127.0.0.1:{self.model.server_address[1]}/v1", "--model", "stand-in",
            "--keep-last-observations", "3", "--workers", "2", "--out", str(self.out), *extra,
        ]  # fmt: skip
        with mock.patch.object(sys, "argv", argv):
            collect.main()

    def _record(self) -> list[dict]:
        return [json.loads(line) for line in (self.out / "episodes.jsonl").read_text().splitlines()]

    def test_plan_plays_its_train_seeds_once_and_a_rerun_resumes(self):
        self._collect("--plan", "stone_age=2", "wood_age=1", "--seed-base", "500")
        rows = self._record()
        self.assertEqual(sorted((row["task"], row["seed"]) for row in rows), [
            ("stone_age", 500), ("stone_age", 501), ("wood_age", 500),
        ])  # fmt: skip
        self.assertTrue(all(row["score"]["root_reached"] for row in rows))
        self.assertEqual(len(list((self.out / "logs").glob("*.sft.jsonl"))), 3)
        self.assertEqual(json.loads((self.out / "summary.json").read_text())["overall"]["episodes"], 3)
        calls = len(StandInModel.seen_bodies)

        self._collect("--plan", "stone_age=3", "wood_age=1", "--seed-base", "500")
        self.assertEqual([(row["task"], row["seed"]) for row in self._record()[3:]], [("stone_age", 502)])
        self.assertEqual(len(StandInModel.seen_bodies) - calls, len(STONE_AGE_SCRIPT))

    def test_a_failed_episode_is_played_again_until_it_failed_twice(self):
        self.out.mkdir(parents=True)
        failure = {"task": "stone_age", "seed": 500, "error": "GameServiceError: sidecar gone"}
        (self.out / "episodes.jsonl").write_text(json.dumps(failure) + "\n")
        self._collect("--plan", "stone_age=1", "--seed-base", "500")
        self.assertIn("score", self._record()[-1])

        (self.out / "episodes.jsonl").write_text((json.dumps(failure) + "\n") * 2)
        calls = len(StandInModel.seen_bodies)
        self._collect("--plan", "stone_age=1", "--seed-base", "500")
        self.assertEqual(len(StandInModel.seen_bodies), calls)
        self.assertEqual(len(self._record()), 2)

    def test_a_plan_reaching_the_test_seeds_is_refused(self):
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            self._collect("--plan", "stone_age=2", "--seed-base", str(TEST_SEED_OFFSET - 1))
        self.assertEqual(StandInModel.seen_bodies, [])

    def test_no_episode_starts_once_the_stop_file_exists(self):
        stop = Path(self.tmp.name) / "stop"
        stop.touch()
        self._collect("--plan", "stone_age=2", "--seed-base", "500", "--stop-file", str(stop))
        self.assertEqual(StandInModel.seen_bodies, [])
        self.assertEqual(json.loads((self.out / "summary.json").read_text())["overall"]["episodes"], 0)

    def test_an_episode_survives_as_many_toolless_replies_as_allowed(self):
        hesitant = ThreadingHTTPServer(("127.0.0.1", 0), _HesitantModel)
        threading.Thread(target=hesitant.serve_forever, daemon=True).start()
        self.addCleanup(hesitant.server_close)
        self.addCleanup(hesitant.shutdown)
        url = f"http://127.0.0.1:{hesitant.server_address[1]}/v1"
        self._collect("--plan", "stone_age=1", "--seed-base", "500", "--llm-url", url)
        self._collect("--plan", "stone_age=1", "--seed-base", "600", "--llm-url", url, "--max-no-tool-retries", "3")
        ended, played = self._record()
        self.assertEqual((ended["turns"], ended["score"]["root_reached"]), (0, False))
        self.assertTrue(played["score"]["root_reached"])

    def test_openrouter_requests_carry_its_reasoning_object_and_skip_providers(self):
        self._collect("--plan", "stone_age=1", "--seed-base", "500", "--openrouter", "--ignore-providers", "A,B")
        sent = StandInModel.seen_bodies[0]
        self.assertEqual(sent["reasoning"], {"effort": "low"})
        self.assertEqual(sent["provider"], {"ignore": ["A", "B"]})
        self.assertNotIn("stop", sent)
        self.assertNotIn("reasoning_effort", sent)

    def test_a_served_model_gets_the_call_stop_and_a_top_level_effort(self):
        self._collect("--plan", "stone_age=1", "--seed-base", "500")
        sent = StandInModel.seen_bodies[0]
        self.assertEqual(sent["stop"], ["<|call|>"])
        self.assertEqual(sent["reasoning_effort"], "low")
        self.assertNotIn("reasoning", sent)


if __name__ == "__main__":
    unittest.main()
