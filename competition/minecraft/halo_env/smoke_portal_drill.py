#!/usr/bin/env python3
"""Live Paper + Mineflayer smoke test for portal_frame_drill via GameClient.

Verifies on a real mineflayer mcgame HTTP server:
1. Backend is strictly `mineflayer` (`/v1/health`).
2. Negative control (seed 2000000): placing 6 obsidian in a flat horizontal line
   keeps `world:obsidian_blocks <= 2` (cannot reach `portal_obsidian_6` or `10`).
3. Positive control (disjoint seeds 2000001+): building a real 4x5 hollow vertical
   obsidian frame anchored on a live scanned obsidian block, lighting the bottom
   obsidian face with flint_and_steel, and calling `goto(target="nether_portal")`
   progresses through milestones (2 -> 6 -> 10 -> portal_lit -> entered:nether) and
   reaches `dimension == "nether"` with `score["root_reached"] == True` and `objective == 1.0`.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from halo_env.collect_verified_portal_demos import plan_portal_from_pedestal
from mcgame.client import GameClient, GameServiceError


def _reset_with_retry(client: GameClient, task: str, seed: int, attempts: int = 3) -> dict:
    for attempt in range(1, attempts + 1):
        try:
            return client.reset([{"task": task, "seed": seed}])[0]
        except GameServiceError as exc:
            if attempt == attempts:
                raise
            print(f"  reset retry {attempt}/{attempts} for seed={seed} after: {exc}", flush=True)
            time.sleep(3)
    raise AssertionError("unreachable")


def _place_anchor_block(client: GameClient, ep: str, block: str) -> tuple[int, int, int]:
    """Place one block using Mineflayer's own valid-spot finder, then scan its exact (x,y,z)."""
    turn = client.step([{"episode_id": ep, "tool": "place", "args": {"block": block}}])[0]
    res = turn["observation"]["result"]
    print(f"  anchor place({block}) -> ok={res['ok']} msg={res['message']!r}", flush=True)
    assert res["ok"], f"Anchor {block} placement failed: {res}"
    scan = client.step([{"episode_id": ep, "tool": "scan", "args": {"radius": 5, "block": block}}])[0]
    msg = scan["observation"]["result"]["message"]
    print(f"  anchor scan({block}) -> {msg!r}", flush=True)
    m = re.search(rf"{re.escape(block)}\((-?\d+)\s+(-?\d+)\s+(-?\d+)\)", msg)
    assert m, f"Could not parse {block} coords from scan: {msg!r}"
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def test_negative_flat_line(client: GameClient, seed: int) -> None:
    print(f"\n=== NEGATIVE CONTROL: flat horizontal obsidian line (seed={seed}) ===", flush=True)
    reset = _reset_with_retry(client, "portal_frame_drill", seed)
    ep = reset["episode_id"]
    max_frame = 0
    placed_ok = 1
    try:
        bx, by, bz = _place_anchor_block(client, ep, "obsidian")
        for dx in range(1, 6):
            turn = client.step([{
                "episode_id": ep,
                "tool": "place",
                "args": {"block": "obsidian", "x": bx + dx, "y": by, "z": bz},
            }])[0]
            obs = turn["observation"]
            res = obs["result"]
            if res["ok"]:
                placed_ok += 1
            fc = obs["stats"].get("world:obsidian_blocks", 0)
            max_frame = max(max_frame, fc)
            print(
                f"  flat dx={dx}: ok={res['ok']} msg={res['message']!r} "
                f"world:obsidian_blocks={fc} obj={turn['score']['objective']:.3f}",
                flush=True,
            )
    finally:
        try:
            client.close([ep])
        except Exception:
            pass
    print(f"Negative control summary: placed_ok={placed_ok}, max world:obsidian_blocks={max_frame}", flush=True)
    assert placed_ok >= 4, f"Expected >=4 flat obsidian placements to test negative control, got {placed_ok}"
    assert max_frame <= 2, f"NEGATIVE CONTROL FAILED: flat line scored world:obsidian_blocks={max_frame} > 2!"
    print("NEGATIVE CONTROL PASSED!", flush=True)


def test_positive_portal_entry(client: GameClient, seeds: list[int]) -> None:
    for seed in seeds:
        print(f"\n=== POSITIVE CONTROL: 4x5 portal + real Nether entry (seed={seed}) ===", flush=True)
        reset = _reset_with_retry(client, "portal_frame_drill", seed)
        ep = reset["episode_id"]
        obs = reset["observation"]
        sx, sy, sz = obs["position"]
        init_obs = obs["stats"].get("world:obsidian_blocks", 0)
        print(f"  spawn={obs['position']} init_obs={init_obs} inv={obs['inventory']}", flush=True)
        assert init_obs == 0, f"Positive control seed {seed} was not clean (init world:obsidian_blocks={init_obs})"
        objs = [0.0]
        solved = False
        try:
            bx, by, bz = _place_anchor_block(client, ep, "cobblestone")
            axis = "z" if abs(bx - sx) >= abs(bz - sz) else "x"
            print(f"  pedestal=({bx},{by},{bz}) -> frame axis={axis} at base y={by+1}", flush=True)
            for idx, (_thought, name, args) in enumerate(plan_portal_from_pedestal(bx, by, bz, axis=axis)):
                turn = client.step([{"episode_id": ep, "tool": name, "args": args}])[0]
                obs = turn["observation"]
                res = obs["result"]
                obj = turn["score"]["objective"]
                objs.append(obj)
                stats = {k: v for k, v in obs["stats"].items() if k.startswith(("world:", "entered:"))}
                print(
                    f"  step {idx+1:2d} {name}({args}) -> ok={res['ok']} msg={res['message']!r} "
                    f"dim={obs['dimension']} stats={stats} obj={obj:.3f}",
                    flush=True,
                )
                if not res["ok"]:
                    print(f"  aborting seed={seed} early on failed step {idx+1} (avoiding incomplete ignition)", flush=True)
                    break
                if turn["score"].get("root_reached") and obs["stats"].get("entered:nether", 0) >= 1:
                    solved = True
                    break
        finally:
            try:
                client.close([ep])
            except Exception:
                pass
        if solved:
            print(f"POSITIVE CONTROL PASSED on seed={seed}! objective trajectory={objs}", flush=True)
            assert obs["dimension"] == "nether", f"Expected dimension=nether, got {obs['dimension']}"
            assert obs["stats"].get("world:obsidian_blocks", 0) >= 10
            assert obs["stats"].get("world:nether_portal", 0) == 1
            assert obs["stats"].get("entered:nether", 0) == 1
            return
        print(f"  seed={seed} did not solve (terrain obstacle?), trying next seed...", flush=True)
    raise SystemExit("POSITIVE CONTROL FAILED on all candidate seeds!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--seeds", default="2000000,2000001,2000002,2000003,2000004")
    args = ap.parse_args()
    client = GameClient(args.server)
    health = client.health()
    print(f"health: {health}", flush=True)
    assert health.get("backend") == "mineflayer", f"Expected mineflayer backend, got {health!r}"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert len(seeds) >= 2, "Need at least 2 disjoint seeds (negative, positive...)"
    test_negative_flat_line(client, seeds[0])
    test_positive_portal_entry(client, seeds[1:])
    print("\nALL LIVE PAPER PORTAL DRILL SMOKE TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
