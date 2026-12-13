#!/usr/bin/env python3
"""Collect 100% environment-verified portal-building trajectories via mcgame GameClient.

NOTE: Unverified on a full live-Paper multi-seed batch until a CPU pilot passes;
run a cheap CPU pilot on training-only seeds (< TEST_SEED_OFFSET) before any paid SFT.

Matches `build_sft_dataset.py` row formatting and `keep_last_observations` history trimming
(`mcgame.history.replies_to_shorten` / `shortened_reply`). Every observation and action
comes from a live `mineflayer` server, starting with the observed cobblestone pedestal,
`scan(cobblestone)`, and perpendicular elevated 4x5 frame verified in `smoke_portal_drill.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from halo_env.build_dataset import TEST_SEED_OFFSET
from mcgame.actions import TOOL_SCHEMAS
from mcgame.client import GameClient, GameServiceError
from mcgame.history import replies_to_shorten, shortened_reply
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


def _reset_with_retry(client: GameClient, task_id: str, seed: int, attempts: int = 5) -> dict:
    for attempt in range(1, attempts + 1):
        try:
            return client.reset([{"task": task_id, "seed": seed}])[0]
        except GameServiceError:
            if attempt == attempts:
                raise
            time.sleep(3)
    raise AssertionError("unreachable")


def _view(history: list[dict], keep_last_observations: int) -> list[dict]:
    shorten = replies_to_shorten([m["role"] for m in history], keep_last_observations)
    return [
        {**m, "content": shortened_reply(m["content"])} if idx in shorten else m
        for idx, m in enumerate(history)
    ]


def run_episode(client: GameClient, task_id: str, seed: int) -> tuple[bool, list[dict]]:
    """Run one live pedestal-anchored portal episode via GameClient and return (verified_solved, messages)."""
    if seed >= TEST_SEED_OFFSET:
        raise ValueError(f"Refusing test seed {seed} >= {TEST_SEED_OFFSET} for training collection")
    reset = _reset_with_retry(client, task_id, seed)
    ep_id = reset["episode_id"]
    obs = reset["observation"]
    if obs.get("stats", {}).get("world:obsidian_blocks", 0) != 0:
        client.close([ep_id])
        return False, []

    sx, _sy, sz = obs["position"]
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{reset['task_prompt']}\n\n{reset['text']}"},
    ]
    step_num = 0

    def _do(thought: str, name: str, args: dict) -> dict | None:
        nonlocal step_num
        call_id = f"call_{seed}_{step_num}"
        step_num += 1
        messages.append({
            "role": "assistant",
            "content": thought,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }],
        })
        turn = client.step([{"episode_id": ep_id, "tool": name, "args": args}])[0]
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": turn["text"],
        })
        if not turn["observation"]["result"]["ok"]:
            return None
        return turn

    verified = False
    try:
        # 1. Place cobblestone pedestal and scan its live coordinates (recorded in trajectory)
        t_ped = _do("Place a cobblestone pedestal on solid ground beside me to anchor the 4x5 portal above grass.", "place", {"block": "cobblestone"})
        if t_ped is None:
            return False, messages
        t_scan = _do("Scan nearby cobblestone to confirm the exact coordinates of my pedestal.", "scan", {"radius": 5, "block": "cobblestone"})
        if t_scan is None:
            return False, messages
        m = re.search(r"cobblestone\((-?\d+)\s+(-?\d+)\s+(-?\d+)\)", t_scan["observation"]["result"]["message"])
        if not m:
            return False, messages
        bx, by, bz = int(m.group(1)), int(m.group(2)), int(m.group(3))
        axis = "z" if abs(bx - sx) >= abs(bz - sz) else "x"

        # 2. Execute perpendicular elevated 4x5 frame, ignite bottom face, enter portal
        last_turn = t_scan
        for thought, name, args in plan_portal_from_pedestal(bx, by, bz, axis=axis):
            turn = _do(thought, name, args)
            if turn is None:
                return False, messages
            last_turn = turn
            sc = turn["score"]
            st = turn["observation"].get("stats", {})
            if (
                sc.get("root_reached")
                and sc.get("objective", 0.0) >= 0.9999
                and turn["observation"].get("dimension") == "nether"
                and st.get("world:obsidian_blocks", 0) >= 10
                and st.get("world:nether_portal", 0) == 1
                and st.get("entered:nether", 0) >= 1
            ):
                verified = True
                break
            if turn.get("done"):
                break
    finally:
        try:
            client.close([ep_id])
        except Exception:
            pass
    return verified, messages


def to_sft_rows(
    messages: list[dict],
    task_id: str,
    seed: int,
    keep_last_observations: int = 3,
) -> list[dict]:
    """Emit one SFT row per assistant turn with `build_sft_dataset.py` history trimming."""
    tools_json = json.dumps(TOOL_SCHEMAS)
    rows: list[dict] = []
    history = list(messages[:2])
    step_idx = 0
    i = 2
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "assistant":
            rows.append({
                "prompt": [*_view(history, keep_last_observations), msg],
                "tools": tools_json,
                "reasoning_effort": "low",
                "task": task_id,
                "seed": seed,
                "episode_id": f"verified-{task_id}-{seed}",
                "step": step_idx,
            })
            step_idx += 1
            history.append({"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]})
            if i + 1 < len(messages) and messages[i + 1].get("role") == "tool":
                history.append(messages[i + 1])
                i += 2
                continue
        i += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--task", default="portal_frame_drill")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--start-seed", type=int, default=500001)
    ap.add_argument("--target-episodes", type=int, default=0)
    ap.add_argument("--keep-last-observations", type=int, default=3)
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
            if args.target_episodes and kept_eps >= args.target_episodes:
                break
            seed = args.start_seed + i
            try:
                solved, msgs = run_episode(client, args.task, seed)
            except Exception as exc:
                print(f"seed={seed} skipped_error={exc}", flush=True)
                continue
            print(f"seed={seed} verified_solved={solved} turns={len([m for m in msgs if m['role'] == 'assistant'])}", flush=True)
            if solved:
                rows = to_sft_rows(msgs, args.task, seed, keep_last_observations=args.keep_last_observations)
                for row in rows:
                    f.write(json.dumps(row) + "\n")
                f.flush()
                kept_eps += 1
                kept_rows += len(rows)
    print(f"Collected {kept_eps} verified solved episodes ({kept_rows} SFT rows) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
