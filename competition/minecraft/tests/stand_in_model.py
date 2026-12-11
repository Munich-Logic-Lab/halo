"""A stand-in model server for the batch-runner tests: it plays a fixed script that solves stone_age on the fake
backend, and keeps every request body it was sent."""

import json
from http.server import BaseHTTPRequestHandler

# Solves stone_age from nothing on the fake backend.
STONE_AGE_SCRIPT = [
    ("mine", {"block": "oak_log", "count": 3}),
    ("craft", {"item": "oak_planks", "count": 12}),
    ("craft", {"item": "stick", "count": 4}),
    ("craft", {"item": "wooden_pickaxe"}),
    ("mine", {"block": "stone", "count": 3}),
    ("craft", {"item": "stone_pickaxe"}),
]


class StandInModel(BaseHTTPRequestHandler):
    seen_bodies: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen_bodies.append(body)
        data = json.dumps(self.reply(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply(self, body: dict) -> dict:
        """The script's next call, counting the calls the history already holds."""
        turn = sum(bool(message.get("tool_calls")) for message in body["messages"])
        name, args = STONE_AGE_SCRIPT[min(turn, len(STONE_AGE_SCRIPT) - 1)]
        call = {"id": f"c{turn}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}]}

    def log_message(self, *args):
        pass
