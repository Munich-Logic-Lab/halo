"""Offline tests for the standalone Minecraft agentic loop and OpenAI chat client."""

import json
import tempfile
import threading
import unittest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent.llm_client import LLMClientBase, LLMReply, OpenAIChatClient, ToolCall, resolve_tool_name
from agent.loop import NO_TOOL_NUDGE, AgentConfig, compact_messages, run_episode
from deploy.verify_vllm import verify_tool_calling
from mcgame.backends.fake import FakeBackend
from mcgame.client import GameClient
from mcgame.server import build_server
from mcgame.service import GameService
from mcgame.tasks import TASKS


class _ScriptedLLM(LLMClientBase):
    def __init__(self, replies: list[LLMReply]):
        self._replies = list(replies)
        self.seen_messages: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        self.seen_messages.append(list(messages))
        if not self._replies:
            return LLMReply(content="no more scripted replies")
        return self._replies.pop(0)


def _call(idx: int, name: str, args: dict | str, reasoning: str = "") -> LLMReply:
    raw = args if isinstance(args, str) else json.dumps(args)
    return LLMReply(reasoning=reasoning, tool_calls=[ToolCall(id=f"c{idx}", name=name, raw_arguments=raw)])


class TestAgentLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.server = build_server(GameService(FakeBackend()), "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.client = GameClient(f"http://{host}:{port}")

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_iron_age_full_episode_and_sft_export(self) -> None:
        script = [
            _call(
                1,
                "plan",
                {
                    "parent": "g",
                    "subgoals": [
                        {"text": "wood pickaxe", "check": {"has": {"wooden_pickaxe": 1}}},
                        {"text": "stone pickaxe", "check": {"has": {"stone_pickaxe": 1}}},
                        {"text": "iron pickaxe", "check": {"has": {"iron_pickaxe": 1}}},
                    ],
                },
                reasoning="Break iron_age into three checked milestones.",
            ),
            _call(2, "mine", {"block": "oak_log", "count": 3}),
            _call(3, "craft", {"item": "oak_planks", "count": 12}),
            _call(4, "craft", {"item": "stick", "count": 12}),
            _call(5, "craft", {"item": "wooden_pickaxe", "count": 1}),
            _call(6, "mine", {"block": "stone", "count": 11}),
            _call(7, "craft", {"item": "stone_pickaxe", "count": 1}),
            _call(8, "craft", {"item": "furnace", "count": 1}),
            _call(9, "mine", {"block": "coal_ore", "count": 3}),
            _call(10, "mine", {"block": "iron_ore", "count": 3}),
            _call(11, "smelt", {"item": "iron_ingot", "count": 3}),
            _call(12, "craft", {"item": "iron_pickaxe", "count": 1}),
        ]
        llm = _ScriptedLLM(script)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_episode(self.client, llm, AgentConfig(task="iron_age", seed=7), log_dir=tmp)
            self.assertTrue(result.done)
            self.assertTrue(result.score["root_reached"])
            self.assertAlmostEqual(result.score["objective"], 1.0)
            self.assertEqual(
                result.score["milestones_reached"],
                [milestone.name for milestone in TASKS["iron_age"].milestones],
            )
            self.assertIsNotNone(result.steps_log_path)
            self.assertIsNotNone(result.sft_log_path)

            steps = [json.loads(line) for line in Path(result.steps_log_path).read_text().splitlines()]
            self.assertEqual(len(steps), len(script))
            self.assertEqual(steps[0]["reasoning"], "Break iron_age into three checked milestones.")

            sft_rows = [json.loads(line) for line in Path(result.sft_log_path).read_text().splitlines()]
            self.assertEqual(len(sft_rows), 1)
            row = sft_rows[0]
            self.assertEqual(len(row["tools"]), 15)
            assistant_calls = [m for m in row["messages"] if m["role"] == "assistant" and "tool_calls" in m]
            self.assertEqual(len(assistant_calls), len(script))
            for msg in assistant_calls:
                raw_args = msg["tool_calls"][0]["function"]["arguments"]
                self.assertIsInstance(raw_args, str)
                self.assertIsInstance(json.loads(raw_args), dict)

    def test_recovery_from_no_tool_malformed_json_and_extra_calls(self) -> None:
        script = [
            LLMReply(content="Thinking out loud without calling a tool."),
            _call(1, "mine", "{not valid json"),
            _call(2, "fly", {}),  # unknown tool rejected by mcgame
            LLMReply(
                tool_calls=[
                    ToolCall(id="c3a", name="mine", raw_arguments=json.dumps({"block": "oak_log", "count": 1})),
                    ToolCall(id="c3b", name="craft", raw_arguments=json.dumps({"item": "oak_planks", "count": 1})),
                ]
            ),
        ]
        llm = _ScriptedLLM(script)
        events = []
        result = run_episode(
            self.client,
            llm,
            AgentConfig(task="iron_age", seed=0, max_turns=2, max_no_tool_retries=2, on_step=events.append),
        )
        self.assertEqual(result.turns, 2)
        self.assertEqual(events[0].observation_text, NO_TOOL_NUDGE)
        self.assertIn("Invalid JSON arguments", events[1].observation_text)
        self.assertFalse(events[2].action_valid)
        self.assertTrue(events[3].action_valid)
        self.assertIn("ignored 1 extra tool call", events[3].note)

    def test_compact_messages_preserves_prefix_and_tool_pairs(self) -> None:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for idx in range(5):
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{idx}"}]})
            messages.append({"role": "tool", "tool_call_id": f"c{idx}", "content": f"obs {idx}"})

        compacted = compact_messages(messages, history_turns=2)
        self.assertEqual(compacted[:2], messages[:2])
        self.assertEqual(len(compacted), 2 + 4)
        self.assertEqual(compacted[2]["role"], "assistant")
        self.assertEqual(compacted[2]["tool_calls"][0]["id"], "c3")
        self.assertEqual(compacted[-1]["content"], "obs 4")

        shortened = compact_messages(messages, history_turns=3, keep_last_observations=1)
        self.assertIn("[older state omitted]", shortened[3]["content"])
        self.assertIn("[older state omitted]", shortened[5]["content"])
        self.assertEqual(shortened[-1]["content"], "obs 4")

    def test_openai_chat_client_sends_stop_and_parses_reasoning(self) -> None:
        captured: dict = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                captured["path"] = self.path
                captured["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reply = {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Need oak logs first.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "mine", "arguments": '{"block": "oak_log", "count": 2}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"total_tokens": 42},
                }
                data = json.dumps(reply).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

        http_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=http_server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = http_server.server_address
            client = OpenAIChatClient(base_url=f"http://{host}:{port}/v1", model="unsloth/gpt-oss-20b-BF16")
            reply = client.chat([{"role": "user", "content": "hi"}], tools=self.client.tools())
            self.assertEqual(captured["path"], "/v1/chat/completions")
            self.assertEqual(captured["body"]["stop"], ["<|call|>"])
            self.assertEqual(reply.reasoning, "Need oak logs first.")
            self.assertEqual(len(reply.tool_calls), 1)
            self.assertEqual(reply.tool_calls[0].name, "mine")
            self.assertEqual(json.loads(reply.tool_calls[0].raw_arguments), {"block": "oak_log", "count": 2})

            report = verify_tool_calling(f"http://{host}:{port}/v1", model="unsloth/gpt-oss-20b-BF16")
            self.assertEqual(report["tool"], "mine")
            self.assertEqual(report["args"], {"block": "oak_log", "count": 2})
        finally:
            http_server.shutdown()
            http_server.server_close()

    def test_verify_tool_calling_fails_when_parser_drops_tool_calls(self) -> None:
        class BrokenParserHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                reply = {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": 'commentary to=functions.mine json{"block": "oak_log"}',
                            },
                        }
                    ]
                }
                data = json.dumps(reply).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

        http_server = ThreadingHTTPServer(("127.0.0.1", 0), BrokenParserHandler)
        thread = threading.Thread(target=http_server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = http_server.server_address
            with self.assertRaisesRegex(RuntimeError, "no parsed tool_calls"):
                verify_tool_calling(f"http://{host}:{port}/v1", model="unsloth/gpt-oss-20b-BF16")
        finally:
            http_server.shutdown()
            http_server.server_close()


if __name__ == "__main__":
    unittest.main()


class ToolNameResolutionTests(unittest.TestCase):
    def test_glued_channel_words_resolve_to_the_declared_tool(self):
        declared = ["mine", "craft", "drop", "done"]
        self.assertEqual(resolve_tool_name("mine<|channel|>commentary", declared), "mine")
        self.assertEqual(resolve_tool_name("craftjson", declared), "craft")
        self.assertEqual(resolve_tool_name("craft", declared), "craft")
        self.assertEqual(resolve_tool_name("teleport", declared), "teleport")
