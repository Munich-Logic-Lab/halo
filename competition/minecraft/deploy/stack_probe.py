"""One real episode against a running game service: the stack proof, with no GPU.

    python competition/minecraft/deploy/stack_probe.py --port 8765

It starts a wood_age episode, reads the first observation, calls the service's own
step endpoint once (any tool the task accepts), closes the episode and prints a
line per check. Exit code 0 means Paper, the Mineflayer sidecar and the game
contract answered end to end.
"""

import argparse
import json
import sys
import urllib.request


def call(port: int, path: str, body: dict | None = None, timeout: float = 900.0):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Play one episode against a running game service.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--task", default="wood_age")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        health = call(args.port, "/v1/health")
        print(f"health: {health}")
        # /v1/tools answers TOOL_SCHEMAS itself: a list of OpenAI function schemas.
        tools = call(args.port, "/v1/tools")
        if isinstance(tools, dict):
            tools = tools["tools"]
        names = [tool["function"]["name"] for tool in tools]
        print(f"tools: {len(names)} ({', '.join(names[:6])}...)")

        # /v1/reset answers one reply dict per requested episode (service.reset).
        (episode,) = call(args.port, "/v1/reset", {"episodes": [{"task": args.task, "seed": args.seed}]})
        if isinstance(episode, list):  # an older reply shape: one dict per episode, wrapped
            (episode,) = episode
        episode_id = episode["episode_id"]
        print(f"reset: episode {episode_id}")
        print(f"first observation: {episode.get('text', '')[:300]!r}")
        print(f"score: {episode.get('score')}")
    except Exception as error:  # any failure here is the stack answer, so report it and stop
        print(f"FAILED before the first turn: {type(error).__name__}: {error}")
        return 1

    # One tool call: the schema's first tool with empty arguments, which the service
    # either accepts or refuses with a reason. A refusal still proves the round trip.
    name = names[0]
    try:
        reply = call(args.port, "/v1/step", {"steps": [{"episode_id": episode_id, "tool": name, "args": {}}]})
        turn = reply[0] if isinstance(reply, list) else reply
        print(f"step {name}: done={turn.get('done')} text={turn.get('text', '')[:200]!r}")
    except Exception as error:
        print(f"step {name} failed: {type(error).__name__}: {error}")
        return 1
    finally:
        try:
            call(args.port, "/v1/close", {"episode_ids": [episode_id]}, timeout=120)
            print("closed")
        except Exception as error:
            print(f"close failed (harmless): {type(error).__name__}: {error}")
    print("STACK OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
