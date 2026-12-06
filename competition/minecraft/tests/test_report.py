"""Tests for the run browser: episodes from real agent logs, ranked, the best per task marked, videos linked."""

import json
import tempfile
import threading
import unittest
from pathlib import Path

from agent.llm_client import LLMClientBase, LLMReply, ToolCall
from agent.loop import AgentConfig, run_episode
from agent.report import build_page
from mcgame.backends.fake import FakeBackend
from mcgame.client import GameClient
from mcgame.server import build_server
from mcgame.service import GameService


class _ScriptedLLM(LLMClientBase):
    def __init__(self, calls: list[tuple[str, dict]]):
        self._replies = [
            LLMReply(tool_calls=[ToolCall(id=f"c{index}", name=name, raw_arguments=json.dumps(args))])
            for index, (name, args) in enumerate(calls)
        ]

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        return self._replies.pop(0) if self._replies else LLMReply(content="done")


_WINNING = [
    ("mine", {"block": "oak_log", "count": 1}),
    ("craft", {"item": "oak_planks", "count": 4}),
    ("craft", {"item": "stick", "count": 4}),
    ("mine", {"block": "oak_log", "count": 1}),
    ("craft", {"item": "oak_planks", "count": 4}),
    ("craft", {"item": "wooden_pickaxe"}),
]
_LOSING = [("mine", {"block": "stone"}), ("mine", {"block": "oak_log", "count": 1})]


class RunBrowserTests(unittest.TestCase):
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

    def _play(self, calls, seed, max_turns):
        config = AgentConfig(task="wood_age", seed=seed, max_turns=max_turns)
        return run_episode(self.client, _ScriptedLLM(calls), config, log_dir=self.logs)

    def test_episodes_ranked_best_marked_and_video_linked(self):
        win = self._play(_WINNING, seed=1, max_turns=10)
        self._play(_LOSING, seed=2, max_turns=2)
        win.steps_log_path.with_name(win.steps_log_path.name.removesuffix(".steps.jsonl") + ".mp4").write_bytes(b"")
        page_dir = Path(self.tmp.name) / "page"
        page, episodes = build_page([("scripted", self.logs)], page_dir)
        self.assertEqual([e["seed"] for e in episodes], [1, 2])
        self.assertEqual([e["best"] for e in episodes], [True, False])
        self.assertTrue(episodes[0]["root_reached"])
        self.assertEqual(episodes[0]["video"], f"../logs/{win.steps_log_path.name.removesuffix('.steps.jsonl')}.mp4")
        self.assertIsNone(episodes[1]["video"])
        self.assertFalse(episodes[1]["steps"][0]["ok"])
        self.assertIn("needs one of wooden_pickaxe", episodes[1]["steps"][0]["result"])
        self.assertIn('"task": "wood_age"', page)
        self.assertNotIn("__DATA__", page)


if __name__ == "__main__":
    unittest.main()
