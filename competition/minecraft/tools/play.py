"""Play episodes of the game service with any OpenAI-compatible chat model and save the trajectories as JSONL.

    PYTHONPATH=competition/minecraft python3 competition/minecraft/tools/play.py \\
        --service http://localhost:8765 --model-url http://localhost:8000/v1 --model Qwen/Qwen3-1.7B \\
        --task iron_age --seeds 0 1 2 --out /tmp/plays.jsonl

For a hosted model, pass its base URL and put the key in the env variable named by --api-key-env. Standard
library only. One episode at a time per worker; --workers runs several at once.
"""

import argparse
import json
import logging
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from mcgame.client import GameClient

logger = logging.getLogger(__name__)


def _chat(url: str, api_key: str | None, body: dict, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def play_episode(args: argparse.Namespace, client: GameClient, tools: list[dict], seed: int) -> dict:
    """Play one episode to its end; return the messages, the final score and timings."""
    (first,) = client.reset([{"task": args.task, "seed": seed}])
    episode = first["episode_id"]
    messages = [
        {"role": "system", "content": first["system_prompt"]},
        {"role": "user", "content": f"{first['task_prompt']}\n\n{first['text']}"},
    ]
    started, done, turns = time.monotonic(), first["done"], 0
    try:
        while not done and turns < args.max_turns:
            turns += 1
            body = {
                "model": args.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
            }
            message = _chat(args.model_url, os.environ.get(args.api_key_env or "", None), body, args.request_timeout)[
                "choices"
            ][0]["message"]
            calls = message.get("tool_calls") or []
            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    **({"tool_calls": calls[:1]} if calls else {}),
                }
            )
            if not calls:
                messages.append({"role": "user", "content": "Call exactly one tool to act in the game."})
                continue
            call = calls[0]
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = None
            if not isinstance(arguments, dict):
                result_text, done = "Error: the tool arguments are not a JSON object.", False
            else:
                (reply,) = client.step([{"episode_id": episode, "tool": call["function"]["name"], "args": arguments}])
                result_text, done = reply["text"], reply["done"]
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": call["function"]["name"],
                    "content": result_text,
                }
            )
            if args.verbose:
                logger.info(
                    "[seed %d turn %d] %s %s -> %s",
                    seed,
                    turns,
                    call["function"]["name"],
                    arguments,
                    result_text.splitlines()[0],
                )
    finally:
        (score,) = client.close([episode])
    return {
        "task": args.task,
        "seed": seed,
        "model": args.model,
        "turns": turns,
        "seconds": round(time.monotonic() - started, 1),
        "score": score,
        "messages": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--service", default="http://localhost:8765")
    parser.add_argument("--model-url", required=True, help="OpenAI-compatible base URL, ending in /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default=None, help="name of the env variable holding the API key")
    parser.add_argument("--task", default="iron_age")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    client = GameClient(args.service)
    tools = client.tools()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(args.out, "a") as out:
        for result in pool.map(lambda seed: play_episode(args, client, tools, seed), args.seeds):
            out.write(json.dumps(result) + "\n")
            out.flush()
            score = result["score"]
            logger.info(
                "seed %d: objective %.2f, milestones %s, false claims %d, invalid %d, %d turns, %s s",
                result["seed"],
                score["objective"],
                score["milestones_reached"],
                score["false_claims"],
                score["invalid_actions"],
                result["turns"],
                result["seconds"],
            )


if __name__ == "__main__":
    main()
