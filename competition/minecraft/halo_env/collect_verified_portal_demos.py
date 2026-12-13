#!/usr/bin/env python3
"""Collect 100% environment-verified portal-building trajectories via mcgame GameClient.

Every observation and action comes from a live mcgame server (Paper + Mineflayer)
through `GameClient` (`/v1/reset`, `/v1/step`, `/v1/close`) using the exact same
15-tool contract the model uses. Only episodes where the server confirms
`score["root_reached"]` and `entered:nether >= 1` are exported as per-step SFT rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgame.actions import TOOL_SCHEMAS
from mcgame.client import GameClient
from mcgame.service import SYSTEM_PROMPT


def plan_portal_from_pedestal(bx: int, by: int, bz: int, axis: str = "z") -> list[tuple[str, str, dict]]:
    """Build a 4x5 vertical Nether portal frame elevated 1 block above a pedestal at (bx, by, bz).

    Elevating the bottom row to `y = by + 1` and orienting `axis` perpendicular to the
    bot->pedestal vector avoids ground-level grass_block/short_grass collisions and keeps
    the bot off the frame plane. Every block attaches to an already-placed solid block.
    """
    def pt(u: int, dy: int) -> dict:
        if axis == "z":
            return {"x": bx, "y": by + 1 + dy, "z": bz + u}
        return {"x": bx + u, "y": by + 1 + dy, "z": bz}

    return [
        ("Place the first bottom obsidian block on top of the cobblestone pedestal.", "place", {"block": "obsidian", **pt(0, 0)}),
        ("Attach the second bottom obsidian block beside it.", "place", {"block": "obsidian", **pt(1, 0)}),
        ("Place a cobblestone bottom-left corner support block.", "place", {"block": "cobblestone", **pt(-1, 0)}),
        ("Place a cobblestone bottom-right corner support block.", "place", {"block": "cobblestone", **pt(2, 0)}),
        ("Stack obsidian 1/3 on the left pillar.", "place", {"block": "obsidian", **pt(-1, 1)}),
        ("Stack obsidian 2/3 on the left pillar.", "place", {"block": "obsidian", **pt(-1, 2)}),
        ("Stack obsidian 3/3 on the left pillar.", "place", {"block": "obsidian", **pt(-1, 3)}),
        ("Stack obsidian 1/3 on the right pillar.", "place", {"block": "obsidian", **pt(2, 1)}),
        ("Stack obsidian 2/3 on the right pillar.", "place", {"block": "obsidian", **pt(2, 2)}),
        ("Stack obsidian 3/3 on the right pillar.", "place", {"block": "obsidian", **pt(2, 3)}),
        ("Place a cobblestone top-left corner support block.", "place", {"block": "cobblestone", **pt(-1, 4)}),
        ("Place the first top obsidian block adjacent to the top-left corner.", "place", {"block": "obsidian", **pt(0, 4)}),
        ("Place the second top obsidian block to close the 4x5 frame.", "place", {"block": "obsidian", **pt(1, 4)}),
        ("The 4x5 obsidian frame is complete. Ignite the top face of the bottom obsidian block with flint and steel.", "use", {"item": "flint_and_steel", **pt(0, 0)}),
        ("Step into the lit Nether portal to enter the Nether.", "goto", {"target": "nether_portal"}),
    ]


def _plan_portal_frame_actions(origin: list[int]) -> list[tuple[str, str, dict]]:
    """Backwards-compatible wrapper for unit tests."""
    ox, oy, oz = origin
    return [("Scan nearby blocks.", "scan", {"radius": 4})] + plan_portal_from_pedestal(ox + 2, oy - 1, oz, axis="x")


def run_episode(client: GameClient, task_id: str, seed: int) -> tuple[bool, list[dict]]:
    """Run one live episode via GameClient and return (solved, messages)."""
    reset = client.reset([{"task": task_id, "seed": seed}])[0]
    ep_id = reset["episode_id"]
    obs = reset["observation"]
    user_text = f"{reset['task_prompt']}\n\n{reset['text']}"

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    solved = False
    try:
        origin = obs["position"]
        for idx, (thought, name, args) in enumerate(_plan_portal_frame_actions(origin)):
            call_id = f"call_{seed}_{idx}"
            messages.append({
                "role": "assistant",
                "thinking": thought,
                "content": "",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }],
            })
            turn = client.step([{"episode_id": ep_id, "tool": name, "args": args}])[0]
            obs = turn["observation"]
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": turn["text"],
            })
            if turn["score"].get("root_reached") and obs.get("stats", {}).get("entered:nether", 0) >= 1:
                solved = True
                break
            if turn.get("done"):
                break
    finally:
        try:
            client.close([ep_id])
        except Exception:
            pass
    return solved, messages


def to_sft_rows(messages: list[dict], task_id: str, seed: int) -> list[dict]:
    """Emit one SFT row per assistant turn (matching build_sft_dataset.py)."""
    tools_json = json.dumps(TOOL_SCHEMAS)
    rows: list[dict] = []
    step_idx = 0
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            step_idx += 1
            rows.append({
                "prompt": messages[: i + 1],
                "tools": tools_json,
                "reasoning_effort": "low",
                "task": task_id,
                "seed": seed,
                "episode_id": f"verified-{task_id}-{seed}",
                "step": step_idx,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--task", default="portal_frame_drill")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--start-seed", type=int, default=500001)
    ap.add_argument("--require-mineflayer", action="store_true", default=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    client = GameClient(args.server)
    health = client.health()
    if args.require_mineflayer and health.get("backend") != "mineflayer":
        raise SystemExit(f"Expected mineflayer backend, got {health!r}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept_eps = 0
    kept_rows = 0
    with args.out.open("w") as f:
        for i in range(args.seeds):
            seed = args.start_seed + i
            solved, msgs = run_episode(client, args.task, seed)
            print(f"seed={seed} solved={solved} turns={len([m for m in msgs if m['role'] == 'assistant'])}")
            if solved:
                rows = to_sft_rows(msgs, args.task, seed)
                for row in rows:
                    f.write(json.dumps(row) + "\n")
                kept_eps += 1
                kept_rows += len(rows)
    print(f"Collected {kept_eps}/{args.seeds} verified solved episodes ({kept_rows} SFT rows) -> {args.out}")


if __name__ == "__main__":
    main()
