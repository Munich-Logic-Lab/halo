"""Pre-flight verifier for a deployed GPT-OSS-20B vLLM server (Modal or single-GPU box).

Checks /health, /v1/models, and runs one real mcgame tool-calling request to confirm that
vLLM's gpt_oss_text tool parser, reasoning parser, and harmony chat template work end to end.

    PYTHONPATH=competition/minecraft python3.12 competition/minecraft/deploy/verify_vllm.py \\
        --url https://<your-modal-endpoint> --model unsloth/gpt-oss-20b-BF16
"""

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.request

from agent.llm_client import DEFAULT_STOP_TOKENS, OpenAIChatClient
from mcgame.actions import TOOL_SCHEMAS, ActionError, parse_action
from mcgame.service import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def wait_for_health(base_url: str, wait_seconds: int = 120) -> None:
    """Poll GET /health until HTTP 200 or raise TimeoutError."""
    url = base_url.rstrip("/") + "/health"
    deadline = time.monotonic() + wait_seconds
    last_err = ""
    while True:
        try:
            with urllib.request.urlopen(url, timeout=15) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError) as error:
            last_err = str(error)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{url} did not return 200 within {wait_seconds}s (last error: {last_err})")
        time.sleep(3)


def verify_tool_calling(
    v1_url: str,
    model: str,
    api_key: str = "",
    stop: tuple[str, ...] = DEFAULT_STOP_TOKENS,
) -> dict:
    """Send one mcgame prompt and assert the server returns a valid parsed tool call."""
    client = OpenAIChatClient(
        base_url=v1_url,
        model=model,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1024,
        stop=stop,
        timeout=180.0,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Task: Craft a wooden pickaxe.\nYou have at most 20 turns.\n\n"
                "pos: (0, 64, 0)  dim: overworld  time: day  health: 20/20  food: 20/20\n"
                "held: none\n"
                "inv: empty\n"
                "nearby blocks: oak_log (4m), stone (12m)\n"
                "goals:\n"
                "[ ] g Craft a wooden pickaxe."
            ),
        },
    ]
    started = time.monotonic()
    reply = client.chat(messages, TOOL_SCHEMAS)
    elapsed = time.monotonic() - started

    if not reply.tool_calls:
        raise RuntimeError(
            "server returned no parsed tool_calls (check --enable-auto-tool-choice, "
            "--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py, --tool-call-parser gpt_oss_text, "
            f"and --chat-template). Raw content: {reply.content[:300]!r}"
        )

    call = reply.tool_calls[0]
    try:
        args = json.loads(call.raw_arguments)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"tool call {call.name!r} has non-JSON arguments: {call.raw_arguments!r}") from error

    try:
        action = parse_action(call.name, args)
    except ActionError as error:
        raise RuntimeError(f"tool call failed mcgame contract validation: {error}") from error

    return {
        "elapsed_s": round(elapsed, 2),
        "tool": action.name,
        "args": action.args,
        "reasoning": reply.reasoning,
        "usage": reply.usage,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Verify a deployed GPT-OSS vLLM server for mcgame tool calling.")
    parser.add_argument("--url", required=True, help="Server root URL (without /v1), e.g. http://localhost:8000")
    parser.add_argument("--model", default="unsloth/gpt-oss-20b-BF16")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--wait-seconds", type=int, default=120, help="Seconds to wait for /health")
    parser.add_argument("--skip-health", action="store_true", help="Skip /health check (e.g. for hosted API routers)")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    root = args.url.rstrip("/")
    v1_url = root if root.endswith("/v1") else f"{root}/v1"

    if not args.skip_health:
        health_root = root[:-3] if root.endswith("/v1") else root
        logger.info(f"checking {health_root}/health ...")
        wait_for_health(health_root, wait_seconds=args.wait_seconds)
        logger.info("health OK")

    logger.info(f"sending mcgame tool-calling probe to {v1_url} (model={args.model}) ...")
    report = verify_tool_calling(v1_url, args.model, api_key=api_key)
    logger.info(f"PASS in {report['elapsed_s']}s -> {report['tool']}({json.dumps(report['args'])})")
    if report["reasoning"]:
        snippet = " ".join(report["reasoning"].split())[:140]
        logger.info(f"reasoning: {snippet}")
    if report["usage"]:
        logger.info(f"usage:     {report['usage']}")


if __name__ == "__main__":
    main()
