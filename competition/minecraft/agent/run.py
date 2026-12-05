"""CLI entrypoint to run a live Minecraft episode with an OpenAI-compatible LLM endpoint.

    PYTHONPATH=competition/minecraft python3 -m agent.run \\
        --game-url http://localhost:8765 \\
        --llm-url http://localhost:8000/v1 \\
        --model unsloth/gpt-oss-20b-BF16 \\
        --task iron_age --seed 0 --log-dir /tmp/mc-demo
"""

import argparse
import json
import os
import sys

from agent.llm_client import DEFAULT_STOP_TOKENS, OpenAIChatClient
from agent.loop import AgentConfig, StepEvent, run_episode
from mcgame.client import GameClient


def _print_step(event: StepEvent) -> None:
    status = "OK" if event.action_valid else "ERR"
    args_str = json.dumps(event.args, ensure_ascii=False) if event.args is not None else "-"
    tool_str = f"{event.tool}({args_str})" if event.tool else "<no tool>"
    first_line = event.observation_text.splitlines()[0] if event.observation_text else ""
    print(f"[turn {event.turn:02d}] {status:3s} obj={event.objective:.2f}  {tool_str}")
    if event.reasoning:
        snippet = " ".join(event.reasoning.split())
        if len(snippet) > 140:
            snippet = snippet[:137] + "..."
        print(f"          think: {snippet}")
    if event.note:
        print(f"          note:  {event.note}")
    if first_line:
        print(f"          obs:   {first_line}")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Minecraft agent episode against mcgame.")
    parser.add_argument("--game-url", default="http://localhost:8765", help="Base URL of mcgame.server")
    parser.add_argument("--llm-url", required=True, help="OpenAI-compatible /v1 base URL (vLLM, Modal, HF Router)")
    parser.add_argument("--model", default="unsloth/gpt-oss-20b-BF16", help="Served model name")
    parser.add_argument("--api-key-env", default="", help="Optional env var holding a Bearer token")
    parser.add_argument("--task", default="iron_age", help="mcgame task id (e.g. iron_age, into_the_nether)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=None, help="Override task max_turns")
    parser.add_argument("--history-turns", type=int, default=20, help="Trailing assistant turns kept in context (0=all)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--no-stop-call", action="store_true", help="Do not pass stop=['<|call|>'] (for non-GPT-OSS models)")
    parser.add_argument("--log-dir", default="/tmp/mc-demo", help="Directory outside the repo for JSONL episode logs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.api_key_env and not api_key:
        raise SystemExit(f"environment variable {args.api_key_env!r} is unset or empty")

    game_client = GameClient(args.game_url)
    health = game_client.health()
    if not health.get("ok"):
        raise SystemExit(f"game service at {args.game_url} is not healthy: {health}")

    llm_client = OpenAIChatClient(
        base_url=args.llm_url,
        model=args.model,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=() if args.no_stop_call else DEFAULT_STOP_TOKENS,
    )
    config = AgentConfig(
        task=args.task,
        seed=args.seed,
        max_turns=args.max_turns,
        history_turns=args.history_turns,
        on_step=None if args.quiet else _print_step,
    )

    if not args.quiet:
        print(f"=== backend={health.get('backend')} task={args.task} seed={args.seed} model={args.model} ===")

    result = run_episode(game_client, llm_client, config, log_dir=args.log_dir)
    score = result.score
    print(
        f"\n=== DONE: root_reached={score['root_reached']} objective={score['objective']:.3f} "
        f"turns={result.turns} milestones={score['milestones_reached']} "
        f"false_claims={score['false_claims']} invalid_actions={score['invalid_actions']} "
        f"deaths={score['deaths']} ==="
    )
    if result.steps_log_path:
        print(f"steps log: {result.steps_log_path}")
    if result.sft_log_path:
        print(f"sft log:   {result.sft_log_path}")


if __name__ == "__main__":
    main()
