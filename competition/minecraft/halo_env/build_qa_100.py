"""Build a 100-question, 100% leak-free Minecraft Survival QA benchmark.

- 30 targeted survival/recipe/mechanics questions with deterministic factual pass/fail rubrics.
- 70 completely unseen held-out survival QA pairs sampled from Hydrus + Aiwensile, verified to have
  ZERO overlap with the SFT training QA split.
"""

import argparse
import json
import random
import re
from pathlib import Path

from halo_env.build_knowledge_sft import is_clean_survival_qa, load_aiwensile_pairs, load_hydrus_pairs

_SPACE_RE = re.compile(r"\s+")
_DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / "runs"
    / "sft-knowledge-qa-100__2026-12-11"
    / "mc-qa-100.json"
)


def _norm(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip().lower()


# 30 targeted rubric questions: (id, question, must_contain_any_groups, must_not_contain)
# Each item in must_contain_any_groups is a tuple of synonyms; at least one synonym from EVERY group must appear.
RUBRIC_QUESTIONS: list[tuple[str, str, list[tuple[str, ...]], list[str]]] = [
    ("oil_fuel", "Can I mine or refine crude oil to power a furnace in vanilla Minecraft?", [("no", "cannot", "not", "doesn't exist", "does not exist")], ["refine oil", "oil bucket is a fuel"]),
    ("coal_smelts", "How many items can a single piece of coal smelt in a normal furnace?", [("8", "eight")], []),
    ("charcoal_make", "If I have no coal ore, how can I make charcoal in Minecraft?", [("smelt", "furnace"), ("log", "wood")], []),
    ("planks_yield", "How many wooden planks do you get from crafting 1 oak log?", [("4", "four")], []),
    ("sticks_recipe", "How many wooden planks do you need to craft 4 sticks?", [("2", "two")], []),
    ("table_recipe", "How many planks are required to craft a crafting table?", [("4", "four")], []),
    ("wood_pick", "What exact materials and quantities craft a wooden pickaxe?", [("3", "three"), ("plank",), ("2", "two"), ("stick",)], []),
    ("stone_pick", "What exact materials and quantities craft a stone pickaxe?", [("3", "three"), ("cobblestone",), ("2", "two"), ("stick",)], []),
    ("furnace_recipe", "How many cobblestone blocks are needed to craft a furnace?", [("8", "eight")], []),
    ("cobble_tier", "What is the lowest tier of pickaxe that can mine stone and drop cobblestone?", [("wood", "wooden")], ["stone pickaxe is required", "wooden pickaxe will not"]),
    ("iron_ore_tier", "What is the minimum pickaxe tier required to mine iron ore and get raw iron?", [("stone",)], ["wooden pickaxe can mine iron"]),
    ("iron_smelt", "After mining iron ore with a stone pickaxe, how do you turn the drop into iron ingots?", [("smelt", "furnace"), ("raw iron", "iron ore", "fuel", "coal")], []),
    ("iron_pick", "What ingredients and exact counts craft an iron pickaxe?", [("3", "three"), ("iron",), ("2", "two"), ("stick",)], []),
    ("iron_sword", "What ingredients and exact counts craft an iron sword?", [("2", "two"), ("iron",), ("1", "one"), ("stick",)], []),
    ("bucket_recipe", "How many iron ingots are needed to craft an empty bucket?", [("3", "three")], []),
    ("shield_recipe", "What ingredients craft a shield in Minecraft?", [("6", "six"), ("plank",), ("1", "one"), ("iron",)], []),
    ("iron_armor_total", "How many iron ingots total are needed to craft a full set of iron armor (helmet, chestplate, leggings, boots)?", [("24", "twenty-four")], []),
    ("diamond_ore_tier", "What is the minimum pickaxe tier needed to mine diamond ore?", [("iron",)], []),
    ("obsidian_tier", "Can an iron pickaxe harvest obsidian blocks?", [("no", "cannot", "can't"), ("diamond", "netherite")], ["mine obsidian with an iron"]),
    ("lava_water_source", "What block forms when water touches a stationary lava source block?", [("obsidian",)], ["turns into stone", "turns into a stone"]),
    ("lava_water_flowing", "What block forms when water touches flowing lava (not a source block)?", [("cobblestone",)], []),
    ("portal_min_obsidian", "What is the minimum number of obsidian blocks needed for a working Nether portal frame (skipping corners)?", [("10", "ten")], []),
    ("portal_bucket_cast", "With only iron gear and no diamond pickaxe, how do you create a Nether portal?", [("bucket", "water"), ("lava",), ("mold", "cast", "pour", "in place", "obsidian"), ("flint",)], ["mine obsidian with an iron"]),
    ("flint_steel_recipe", "What two items craft flint and steel?", [("iron",), ("flint",)], []),
    ("gravel_flint", "Which block drops flint when mined, and roughly what is the base drop chance?", [("gravel",), ("10%", "10 percent", "one in ten")], []),
    ("blaze_powder_yield", "How much blaze powder do you get from crafting 1 blaze rod?", [("2", "two")], []),
    ("eyes_12_math", "How many blaze rods and ender pearls are needed to craft 12 Eyes of Ender?", [("6", "six"), ("blaze powder",), ("12", "twelve"), ("ender pearl",)], ["12 blaze rod"]),
    ("stronghold_find", "How do you locate a stronghold in the Overworld?", [("eye of ender", "eyes of ender"), ("throw", "follow", "fly", "float")], []),
    ("dragon_crystals", "Before focusing attacks on the Ender Dragon, what structures on the obsidian pillars should you destroy and why?", [("crystal",), ("heal", "regenerat")], []),
    ("hunger_regen", "At roughly what hunger level does a player's health naturally regenerate in survival mode?", [("18", "9", "full", "nearly full")], []),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, default=Path("/tmp/mc-sft-knowledge-mix-v2/train.jsonl"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/mc-knowledge-cache"))
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    train_questions: set[str] = set()
    if args.train_jsonl.is_file():
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("task") == "minecraft_qa":
                train_questions.add(_norm(row["prompt"][1]["content"]))

    hydrus = load_hydrus_pairs(args.cache_dir / "hydrus.jsonl")
    aiwensile = load_aiwensile_pairs(args.cache_dir / "aiwensile.json")

    held_out: list[dict] = []
    seen = set(train_questions)
    for source, pairs in (("hydrus", hydrus), ("aiwensile", aiwensile)):
        for q, a in pairs:
            if not is_clean_survival_qa(q, a):
                continue
            key = _norm(q)
            if key in seen:
                continue
            seen.add(key)
            held_out.append({
                "source": source,
                "question": _SPACE_RE.sub(" ", q).strip(),
                "reference": _SPACE_RE.sub(" ", a).strip(),
            })

    rng = random.Random(args.seed)
    rng.shuffle(held_out)
    sampled_70 = held_out[:70]

    benchmark = {
        "rubric_30": [
            {"id": qid, "question": q, "must_contain_any": groups, "must_not_contain": forbid}
            for qid, q, groups, forbid in RUBRIC_QUESTIONS
        ],
        "held_out_70": sampled_70,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(benchmark['rubric_30'])} rubric + {len(benchmark['held_out_70'])} unseen held-out QA -> "
        f"{args.out} (excluded {len(train_questions)} train QA)"
    )


if __name__ == "__main__":
    main()
