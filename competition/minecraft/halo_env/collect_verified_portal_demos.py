#!/usr/bin/env python3
"""Collect 100% environment-verified portal-building trajectories via mcgame HTTP.

Unlike templated synthetic generators, every observation and action here comes from
a live mcgame server (Paper + Mineflayer or FakeBackend) through the exact same
15-tool contract the model uses. Only episodes where the server confirms
`entered:nether >= 1` (solved=True) are exported to SFT JSONL.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgame.actions import TOOL_SCHEMAS
from mcgame.observation import Observation, render_observation
from mcgame.service import SYSTEM_PROMPT


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def _plan_portal_frame_actions(origin: list[int]) -> list[tuple[str, str, dict]]:
    """Build a 4x5 vertical Nether portal frame anchored on solid ground at (ox+2, oy, oz).

    Every block is placed adjacent to an existing solid block (ground or prior frame/scaffold):
      Bottom row (y=oy):   (ox+2, oy, oz) and (ox+3, oy, oz) — on ground
      Left pillar:         (ox+1, oy, oz) cobble corner, then obsidian at y=oy+1, oy+2, oy+3
      Right pillar:        (ox+4, oy, oz) cobble corner, then obsidian at y=oy+1, oy+2, oy+3
      Top row (y=oy+4):    (ox+1, oy+4, oz) cobble corner, then obsidian at (ox+2, oy+4, oz), (ox+3, oy+4, oz)
      Ignite interior:     use(flint_and_steel, x=ox+2, y=oy+1, z=oz)
      Enter portal:        goto(x=ox+2, y=oy+1, z=oz)
    """
    ox, oy, oz = origin
    bx = ox + 2
    steps: list[tuple[str, str, dict]] = [
        ("Let me scan nearby blocks to confirm flat ground for the 4x5 Nether portal frame.", "scan", {"radius": 4}),
        # Base row (2 obsidian + 2 cobble corners on the ground)
        ("Place the first bottom obsidian block of the portal frame on solid ground.", "place", {"block": "obsidian", "x": bx, "y": oy, "z": oz}),
        ("Place the second bottom obsidian block next to it.", "place", {"block": "obsidian", "x": bx + 1, "y": oy, "z": oz}),
        ("Place a cobblestone bottom-left corner support block.", "place", {"block": "cobblestone", "x": bx - 1, "y": oy, "z": oz}),
        ("Place a cobblestone bottom-right corner support block.", "place", {"block": "cobblestone", "x": bx + 2, "y": oy, "z": oz}),
        # Left pillar (3 obsidian stacked on bottom-left corner)
        ("Stack obsidian 1/3 on the left pillar.", "place", {"block": "obsidian", "x": bx - 1, "y": oy + 1, "z": oz}),
        ("Stack obsidian 2/3 on the left pillar.", "place", {"block": "obsidian", "x": bx - 1, "y": oy + 2, "z": oz}),
        ("Stack obsidian 3/3 on the left pillar.", "place", {"block": "obsidian", "x": bx - 1, "y": oy + 3, "z": oz}),
        # Right pillar (3 obsidian stacked on bottom-right corner)
        ("Stack obsidian 1/3 on the right pillar.", "place", {"block": "obsidian", "x": bx + 2, "y": oy + 1, "z": oz}),
        ("Stack obsidian 2/3 on the right pillar.", "place", {"block": "obsidian", "x": bx + 2, "y": oy + 2, "z": oz}),
        ("Stack obsidian 3/3 on the right pillar.", "place", {"block": "obsidian", "x": bx + 2, "y": oy + 3, "z": oz}),
        # Top-left corner + top bar (2 obsidian supported by top-left cobble corner)
        ("Place a cobblestone top-left corner support block.", "place", {"block": "cobblestone", "x": bx - 1, "y": oy + 4, "z": oz}),
        ("Place the first top obsidian block adjacent to the top-left corner.", "place", {"block": "obsidian", "x": bx, "y": oy + 4, "z": oz}),
        ("Place the second top obsidian block to close the 4x5 frame.", "place", {"block": "obsidian", "x": bx + 1, "y": oy + 4, "z": oz}),
        # Ignite bottom obsidian face & enter portal via target="nether_portal" (actions.js:186-201)
        ("The 4x5 obsidian frame is complete. Ignite the top face of the bottom obsidian block with flint and steel.", "use", {"item": "flint_and_steel", "x": bx, "y": oy, "z": oz}),
        ("Step into the lit Nether portal to enter the Nether.", "goto", {"target": "nether_portal"}),
    ]
    return steps


def run_episode(server_url: str, task_id: str, seed: int) -> tuple[bool, list[dict]]:
    """Run one live episode and return (solved, messages) using the real server observations."""
    reset = _post(f"{server_url}/v1/episodes", {"task": task_id, "seed": seed})
    ep_id = reset["episode_id"]
    obs = reset["observation"]
    goal = reset.get("goal", "Build a 4x5 nether portal frame out of obsidian, light it with flint and steel, and enter the Nether.")

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Goal: {goal}\n\n{render_observation(Observation.from_dict(obs))}"},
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
            step = _post(f"{server_url}/v1/episodes/{ep_id}/step", {"action": {"name": name, "args": args}})
            obs = step["observation"]
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": render_observation(Observation.from_dict(obs)),
            })
            if step.get("solved") or obs.get("stats", {}).get("entered:nether", 0) >= 1:
                solved = True
                break
            if step.get("done"):
                break
    finally:
        try:
            req = urllib.request.Request(f"{server_url}/v1/episodes/{ep_id}", method="DELETE")
            urllib.request.urlopen(req, timeout=15).read()
        except Exception:
            pass
    return solved, messages


def to_sft_rows(messages: list[dict], task_id: str, seed: int) -> list[dict]:
    """Emit one SFT row per assistant turn (matching build_sft_dataset.py).

    Halo's SFT collator trains only on the final assistant message in `prompt`, and
    expects `tools` as a JSON-encoded string.
    """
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
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept_eps = 0
    kept_rows = 0
    with args.out.open("w") as f:
        for i in range(args.seeds):
            seed = args.start_seed + i
            solved, msgs = run_episode(args.server, args.task, seed)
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
