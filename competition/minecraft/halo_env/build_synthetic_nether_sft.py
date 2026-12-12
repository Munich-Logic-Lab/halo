"""Generate synthetic multi-turn `into_the_nether` & underwater-recovery SFT rows in Halo's exact schema.

Uses `mcgame.observation.render_observation`, `mcgame.service.SYSTEM_PROMPT`, and `mcgame.actions.TOOL_SCHEMAS`
directly so observations, `(x y z, dist)` nearby blocks, `scan` outputs, and Harmony tool-call rows match live
Mineflayer rollouts byte-for-byte.

Each episode is expanded into per-turn SFT rows with `keep_last_observations=3` (GRPO parity), covering:
  1. Iron pickaxe -> diamond ore -> diamond pickaxe -> water_bucket on lava -> mine 10 obsidian -> `scan`
     -> place 10-obsidian 4x5 vertical frame at exact (x, y, z) -> flint_and_steel -> enter Nether.
  2. Underwater low-air recovery (`air 9/20` -> `goto` higher y to dry land before acting).
"""

import argparse
import json
import random
from pathlib import Path

from halo_env.build_sft_dataset import REASONING_EFFORT, _view
from mcgame.actions import TOOL_SCHEMAS
from mcgame.observation import ActionResult, Observation, render_observation
from mcgame.service import SYSTEM_PROMPT

_BIOMES = ("plains", "forest", "taiga", "birch_forest", "grove", "meadow", "savanna")
_WOODS = ("oak", "spruce", "birch")


def _portal_frame_coords(x0: int, y0: int, z0: int, axis: str) -> list[tuple[int, int, int]]:
    """10 obsidian coordinates for a corner-less 4-wide x 5-tall vertical Nether portal frame."""
    if axis == "x":
        return [
            (x0 + 1, y0, z0), (x0 + 2, y0, z0),
            (x0, y0 + 1, z0), (x0, y0 + 2, z0), (x0, y0 + 3, z0),
            (x0 + 3, y0 + 1, z0), (x0 + 3, y0 + 2, z0), (x0 + 3, y0 + 3, z0),
            (x0 + 1, y0 + 4, z0), (x0 + 2, y0 + 4, z0),
        ]
    return [
        (x0, y0, z0 + 1), (x0, y0, z0 + 2),
        (x0, y0 + 1, z0), (x0, y0 + 2, z0), (x0, y0 + 3, z0),
        (x0, y0 + 1, z0 + 3), (x0, y0 + 2, z0 + 3), (x0, y0 + 3, z0 + 3),
        (x0, y0 + 4, z0 + 1), (x0, y0 + 4, z0 + 2),
    ]


def _make_obs(
    ok: bool,
    message: str,
    pos: tuple[int, int, int],
    inv: dict[str, int],
    nearby: dict[str, tuple[float, tuple[int, int, int]]],
    *,
    dimension: str = "overworld",
    biome: str = "plains",
    game_time: float = 120.0,
    health: float = 20.0,
    food: int = 20,
    air: int = 20,
    held: str | None = None,
    craftable: list[str] | None = None,
) -> str:
    obs = Observation(
        result=ActionResult(ok=ok, message=message),
        position=pos,
        dimension=dimension,
        time_of_day="day",
        health=health,
        food=food,
        air=air,
        game_time=game_time,
        held=held,
        inventory={k: v for k, v in inv.items() if v > 0},
        nearby_blocks={k: v[0] for k, v in nearby.items()},
        nearby_block_positions={k: v[1] for k, v in nearby.items()},
        biome=biome,
        craftable=craftable or [],
    )
    return render_observation(obs, time_budget_s=3600.0)


def _expand_episode(
    episode_id: str,
    initial_user: str,
    turns: list[tuple[str, str, dict, str]],
    keep_last_observations: int,
) -> list[dict]:
    """Expand `(reasoning, tool_name, args, next_obs_text)` turns into GRPO-parity SFT rows."""
    tools_json = json.dumps(TOOL_SCHEMAS)
    history: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_user},
    ]
    rows: list[dict] = []
    for step_idx, (reasoning, tool_name, args, next_obs) in enumerate(turns):
        call_id = f"{episode_id}_c{step_idx}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": json.dumps(args)},
        }
        target = {"role": "assistant", "content": reasoning, "tool_calls": [call]}
        rows.append(
            {
                "prompt": [*_view(history, keep_last_observations), target],
                "tools": tools_json,
                "reasoning_effort": REASONING_EFFORT,
                "task": "into_the_nether",
                "seed": -1,
                "episode_id": episode_id,
                "step": step_idx,
            }
        )
        history.append({"role": "assistant", "content": "", "tool_calls": [call]})
        history.append({"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": next_obs})
    return rows


def build_portal_episode(rng: random.Random, idx: int, keep_last_observations: int = 3) -> list[dict]:
    """Full end-to-end progression from iron ingots -> diamond pickaxe -> 10 obsidian -> 4x5 portal -> Nether."""
    x0 = rng.randint(-5000, 5000)
    y0 = rng.randint(62, 74)
    z0 = rng.randint(-5000, 5000)
    biome = rng.choice(_BIOMES)
    wood = rng.choice(_WOODS)
    axis = rng.choice(("x", "z"))
    px, py, pz = x0 - 2, y0, z0 - 2
    lava_pos = (x0 + 8, y0 - 1, z0 + 5)
    water_pos = (x0 + 5, y0 - 1, z0 + 4)
    diam_pos = (x0 + 4, -54, z0 + 2)
    gravel_pos = (x0 + 6, y0, z0 - 3)

    inv = {
        "stone_pickaxe": 1,
        "crafting_table": 1,
        "furnace": 1,
        "iron_ingot": 7,
        "stick": 6,
        "cobblestone": 24,
        f"{wood}_planks": 8,
        "coal": 6,
    }
    base_nearby = {
        "stone": (2.0, (px, py - 1, pz)),
        "water": (7.0, water_pos),
        "lava": (11.0, lava_pos),
        "gravel": (8.0, gravel_pos),
        "diamond_ore": (24.0, diam_pos),
    }

    init_obs = _make_obs(
        True,
        "smelted 7 iron_ingot",
        (px, py, pz),
        inv,
        base_nearby,
        biome=biome,
        game_time=240.0,
        held="stone_pickaxe",
        craftable=["iron_pickaxe", "bucket"],
    )
    initial_user = f"Task: Build a nether portal and enter the Nether. You have 60:00 of game time.\n\n{init_obs}"

    turns: list[tuple[str, str, dict, str]] = []

    # 1. Craft iron_pickaxe
    inv1 = {**inv, "iron_ingot": 4, "stick": 4, "iron_pickaxe": 1}
    turns.append((
        "I have 7 iron_ingot and 6 sticks. Craft an iron_pickaxe (3 iron_ingot + 2 sticks) first so I can mine "
        "diamond_ore, keeping 4 iron_ingot for a bucket (3) and flint_and_steel (1).",
        "craft",
        {"item": "iron_pickaxe", "count": 1},
        _make_obs(True, "crafted 1 iron_pickaxe", (px, py, pz), inv1, base_nearby, biome=biome, game_time=244.0, held="iron_pickaxe", craftable=["bucket"]),
    ))

    # 2. Craft bucket
    inv2 = {**inv1, "iron_ingot": 1, "bucket": 1}
    turns.append((
        "Craft an empty bucket (3 iron_ingot) so I can carry water to turn the nearby lava pool into obsidian.",
        "craft",
        {"item": "bucket", "count": 1},
        _make_obs(True, "crafted 1 bucket", (px, py, pz), inv2, base_nearby, biome=biome, game_time=248.0, held="bucket"),
    ))

    # 3. Mine 3 diamond_ore with iron_pickaxe
    inv3 = {**inv2, "diamond": 3}
    turns.append((
        "I have an iron_pickaxe. Mine 3 diamond_ore to get 3 diamonds for a diamond_pickaxe, which is required to "
        "harvest obsidian blocks into my inventory.",
        "mine",
        {"block": "diamond_ore", "count": 3},
        _make_obs(True, "mined 3 diamond_ore, got diamond 3", (px, py, pz), inv3, base_nearby, biome=biome, game_time=340.0, held="iron_pickaxe", craftable=["diamond_pickaxe"]),
    ))

    # 4. Craft diamond_pickaxe
    inv4 = {**inv3, "diamond": 0, "stick": 2, "diamond_pickaxe": 1}
    turns.append((
        "Craft diamond_pickaxe from 3 diamonds and 2 sticks so I can mine 10 obsidian blocks cleanly.",
        "craft",
        {"item": "diamond_pickaxe", "count": 1},
        _make_obs(True, "crafted 1 diamond_pickaxe", (px, py, pz), inv4, base_nearby, biome=biome, game_time=344.0, held="diamond_pickaxe"),
    ))

    # 5. Fill water_bucket
    inv5 = {**inv4, "bucket": 0, "water_bucket": 1}
    turns.append((
        "Fill the empty bucket with water from the nearby water source so I can turn lava sources into obsidian.",
        "use",
        {"item": "bucket", "target": "water"},
        _make_obs(True, f"used bucket on water at {water_pos[0]} {water_pos[1]} {water_pos[2]}", (water_pos[0] - 1, y0, water_pos[2]), inv5, base_nearby, biome=biome, game_time=352.0, held="water_bucket"),
    ))

    # 6. Pour water_bucket on lava to create obsidian
    obs_nearby = {**base_nearby, "obsidian": (2.0, lava_pos)}
    inv6 = {**inv5, "water_bucket": 0, "bucket": 1}
    turns.append((
        "Pour water_bucket onto the nearby lava pool from dry ground to convert lava source blocks into obsidian.",
        "use",
        {"item": "water_bucket", "target": "lava"},
        _make_obs(True, f"used water_bucket on lava at {lava_pos[0]} {lava_pos[1]} {lava_pos[2]}", (lava_pos[0] - 2, y0, lava_pos[2]), inv6, obs_nearby, biome=biome, game_time=362.0, held="bucket"),
    ))

    # 7. Mine 10 obsidian with diamond_pickaxe
    inv7 = {**inv6, "obsidian": 10}
    turns.append((
        "Now that obsidian is formed at the lava pool and I have a diamond_pickaxe, mine 10 obsidian blocks "
        "(minimum for a 4-wide by 5-tall Nether portal frame without corners).",
        "mine",
        {"block": "obsidian", "count": 10},
        _make_obs(True, "mined 10 obsidian, got obsidian 10", (px, py, pz), inv7, obs_nearby, biome=biome, game_time=470.0, held="diamond_pickaxe"),
    ))

    # 8. Mine gravel for 1 flint
    inv8 = {**inv7, "flint": 1}
    turns.append((
        "I have 10 obsidian and 1 iron_ingot. Mine gravel to get 1 flint so I can craft flint_and_steel to light the portal.",
        "mine",
        {"block": "gravel", "count": 4},
        _make_obs(True, "mined 4 gravel, got flint 1, gravel 3", (px, py, pz), inv8, obs_nearby, biome=biome, game_time=495.0, held="diamond_pickaxe", craftable=["flint_and_steel"]),
    ))

    # 9. Craft flint_and_steel
    inv9 = {**inv8, "iron_ingot": 0, "flint": 0, "flint_and_steel": 1}
    turns.append((
        "Craft flint_and_steel from 1 iron_ingot and 1 flint.",
        "craft",
        {"item": "flint_and_steel", "count": 1},
        _make_obs(True, "crafted 1 flint_and_steel", (px, py, pz), inv9, obs_nearby, biome=biome, game_time=498.0, held="flint_and_steel"),
    ))

    # 10. Scan flat area before placing the 4x5 vertical frame
    scan_msg = (
        f"looking at: grass_block at {x0} {y0 - 1} {z0}; blocks(r=3): "
        f"grass_block({x0} {y0 - 1} {z0}), grass_block({x0 + 1} {y0 - 1} {z0}), "
        f"grass_block({x0 + 2} {y0 - 1} {z0}), grass_block({x0 + 3} {y0 - 1} {z0})"
    )
    turns.append((
        "Use scan to check the exact (x, y, z) coordinates of the flat ground in front of me so I can place a "
        "10-obsidian 4x5 vertical Nether portal frame cleanly in empty air.",
        "scan",
        {"radius": 3},
        _make_obs(True, scan_msg, (px, py, pz), inv9, obs_nearby, biome=biome, game_time=500.0, held="obsidian"),
    ))

    # 11..20. Place all 10 obsidian blocks of the 4x5 vertical frame
    frame = _portal_frame_coords(x0, y0, z0, axis)
    cur_inv = dict(inv9)
    t_now = 502.0
    for block_i, (fx, fy, fz) in enumerate(frame, start=1):
        cur_inv = {**cur_inv, "obsidian": 10 - block_i}
        t_now += 2.0
        turns.append((
            f"Place obsidian {block_i}/10 of the 4x5 vertical Nether portal frame (skipping corners) at ({fx}, {fy}, {fz}).",
            "place",
            {"block": "obsidian", "x": fx, "y": fy, "z": fz},
            _make_obs(
                True,
                f"placed obsidian at {fx} {fy} {fz}",
                (px, py, pz),
                cur_inv,
                {**obs_nearby, "obsidian": (2.0, (fx, fy, fz))},
                biome=biome,
                game_time=t_now,
                held="obsidian" if block_i < 10 else "flint_and_steel",
            ),
        ))

    # 21. Ignite the inside bottom obsidian block with flint_and_steel
    bx, by, bz = frame[0]
    portal_interior = (bx, by + 1, bz)
    lit_nearby = {**obs_nearby, "obsidian": (2.0, (bx, by, bz)), "nether_portal": (2.0, portal_interior)}
    turns.append((
        f"All 10 obsidian blocks of the 4x5 frame are placed. Ignite the bottom inside obsidian at ({bx}, {by}, {bz}) "
        "with flint_and_steel to light the Nether portal.",
        "use",
        {"item": "flint_and_steel", "x": bx, "y": by, "z": bz},
        _make_obs(True, f"used flint_and_steel on obsidian at {bx} {by} {bz}", (px, py, pz), cur_inv, lit_nearby, biome=biome, game_time=t_now + 3.0, held="flint_and_steel"),
    ))

    # 22. Step into the lit Nether portal
    turns.append((
        f"The Nether portal is lit at ({portal_interior[0]}, {portal_interior[1]}, {portal_interior[2]}). "
        "Walk into the nether_portal block to enter the Nether.",
        "goto",
        {"target": "nether_portal"},
        _make_obs(
            True,
            "entered the nether",
            (x0 // 8, 64, z0 // 8),
            cur_inv,
            {"netherrack": (1.0, (x0 // 8, 63, z0 // 8)), "obsidian": (2.0, (x0 // 8, 64, z0 // 8))},
            dimension="nether",
            biome="nether_wastes",
            game_time=t_now + 12.0,
            held="diamond_pickaxe",
        ),
    ))

    return _expand_episode(f"synth_portal_{idx:03d}", initial_user, turns, keep_last_observations)


def build_air_recovery_episode(rng: random.Random, idx: int, keep_last_observations: int = 3) -> list[dict]:
    """Underwater air-interrupt recovery: stop retrying `use` underwater, surface to dry land first."""
    x0 = rng.randint(-5000, 5000)
    y0 = rng.randint(40, 58)
    z0 = rng.randint(-5000, 5000)
    biome = rng.choice(_BIOMES)
    air_now = rng.randint(5, 9)

    inv = {
        "iron_pickaxe": 1,
        "stone_pickaxe": 1,
        "water_bucket": 1,
        "cobblestone": 32,
        "iron_ingot": 4,
    }
    underwater_nearby = {
        "water": (0.0, (x0, y0, z0)),
        "stone": (1.0, (x0 + 1, y0, z0)),
        "lava": (3.0, (x0 + 2, y0 - 1, z0 + 1)),
    }
    init_obs = _make_obs(
        False,
        f"interrupted: running out of air, air {air_now}/20",
        (x0, y0, z0),
        inv,
        underwater_nearby,
        biome=biome,
        game_time=310.0,
        air=air_now,
        held="water_bucket",
    )
    initial_user = f"Task: Build a nether portal and enter the Nether. You have 60:00 of game time.\n\n{init_obs}"

    surface_pos = (x0 + 2, y0 + 6, z0)
    dry_nearby = {
        "stone": (1.0, (surface_pos[0], surface_pos[1] - 1, surface_pos[2])),
        "lava": (5.0, (x0 + 2, y0 - 1, z0 + 1)),
        "water": (4.0, (x0, y0 + 3, z0)),
    }
    turns = [
        (
            f"My air is critically low ({air_now}/20) and I am submerged in water (water 0m). Do NOT retry "
            f"use(water_bucket, lava) underwater — move up to ({surface_pos[0]}, {surface_pos[1]}, {surface_pos[2]}) "
            "immediately so I reach air and do not drown.",
            "goto",
            {"x": surface_pos[0], "y": surface_pos[1], "z": surface_pos[2]},
            _make_obs(True, f"arrived at {surface_pos[0]} {surface_pos[1]} {surface_pos[2]}", surface_pos, inv, dry_nearby, biome=biome, game_time=318.0, air=20, held="water_bucket"),
        ),
        (
            "I am now out of the water with full air (20/20). Use scan to check the dry ground and lava "
            "coordinates safely before acting.",
            "scan",
            {"radius": 4},
            _make_obs(
                True,
                f"looking at: stone at {surface_pos[0]} {surface_pos[1] - 1} {surface_pos[2]}; blocks(r=4): stone({surface_pos[0]} {surface_pos[1] - 1} {surface_pos[2]})",
                surface_pos,
                inv,
                dry_nearby,
                biome=biome,
                game_time=320.0,
                air=20,
                held="water_bucket",
            ),
        ),
    ]
    return _expand_episode(f"synth_air_{idx:03d}", initial_user, turns, keep_last_observations)


def build_synthetic_rows(
    n_portal: int = 15,
    n_air: int = 30,
    keep_last_observations: int = 3,
    seed: int = 20261212,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n_portal):
        rows.extend(build_portal_episode(rng, i, keep_last_observations))
    for i in range(n_air):
        rows.extend(build_air_recovery_episode(rng, i, keep_last_observations))
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix-with", type=Path, required=True, help="Existing mixed SFT dir (train.jsonl + test.jsonl)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-portal", type=int, default=15)
    parser.add_argument("--n-air", type=int, default=30)
    parser.add_argument("--keep-last-observations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    synth_rows = build_synthetic_rows(args.n_portal, args.n_air, args.keep_last_observations, args.seed)
    current_tools = json.dumps(TOOL_SCHEMAS)

    base_train = [
        json.loads(line)
        for line in (args.mix_with / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Refresh gameplay rows to the current 15-tool TOOL_SCHEMAS while keeping QA rows at "[]".
    refreshed = [
        ({**row, "tools": current_tools} if row.get("task") != "minecraft_qa" else row)
        for row in base_train
    ]
    last_gameplay = next(row for row in reversed(refreshed) if row.get("task") != "minecraft_qa")
    rest = [row for row in refreshed if row is not last_gameplay]
    combined = [*rest, *synth_rows]
    random.Random(args.seed).shuffle(combined)
    combined.append(last_gameplay)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in combined)
    test_in = args.mix_with / "test.jsonl"
    if test_in.is_file():
        test_rows = [
            ({**json.loads(l), "tools": current_tools} if json.loads(l).get("task") != "minecraft_qa" else json.loads(l))
            for l in test_in.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        with (args.out / "test.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in test_rows)

    stats = {
        "base_rows": len(base_train),
        "synthetic_portal_episodes": args.n_portal,
        "synthetic_air_episodes": args.n_air,
        "synthetic_rows_added": len(synth_rows),
        "total_train_rows": len(combined),
    }
    (args.out / "synthetic_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
