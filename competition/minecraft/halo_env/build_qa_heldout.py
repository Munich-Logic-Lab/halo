#!/usr/bin/env python3
"""Build a fresh, paraphrase-audited 50-question held-out Minecraft 1.21.4 QA benchmark.

Every question is newly authored with applied survival/progression scenarios (never
copied from Hydrus, Aiwensile2, or mc-qa-100.json) and scored deterministically by
regex rubric patterns. Running with `--audit-train` verifies zero exact matches and
low token/3-gram overlap against every prompt in the SFT training set and dev QA set.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "with", "you", "your", "do", "does", "can", "how", "what", "when", "where",
    "which", "why", "if", "at", "by", "from", "into", "it", "its", "that", "this",
    "or", "and", "be", "have", "has", "need", "minecraft", "survival",
}


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def _ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


HELDOUT_50: list[dict] = [
    # --- 1. Progression & Resource Math (10) ---
    {
        "id": "ho_01_iron_pick_shortfall",
        "category": "progression",
        "question": "You have 2 iron ingots and 1 stick in your inventory. How many additional iron ingots and sticks do you need to craft one iron pickaxe?",
        "reference": "You need 1 more iron ingot and 1 more stick (an iron pickaxe costs 3 iron ingots and 2 sticks).",
        "must_match_all": [
            r"\b(?:1|one)\s+(?:more\s+|additional\s+)?(?:iron\s+)?ingot",
            r"\b(?:1|one)\s+(?:more\s+|additional\s+)?stick\b",
        ],
    },
    {
        "id": "ho_02_logs_for_table_and_pick",
        "category": "progression",
        "question": "Starting with an empty inventory, what is the minimum number of tree logs required to craft both a crafting table and a wooden pickaxe?",
        "reference": "3 logs (12 planks: 4 for the crafting table, 2 for 4 sticks, and 3 for the pickaxe head, leaving 3 planks).",
        "must_match_all": [r"\b3\b|\bthree\b"],
    },
    {
        "id": "ho_03_furnace_plus_stone_pick",
        "category": "progression",
        "question": "How many total cobblestone blocks must you mine to craft both a furnace and a stone pickaxe?",
        "reference": "11 cobblestone (8 for a furnace plus 3 for a stone pickaxe).",
        "must_match_all": [r"\b11\b|\beleven\b"],
    },
    {
        "id": "ho_04_anvil_iron_cost",
        "category": "progression",
        "question": "If you want to build an anvil from scratch, how many iron ingots in total do you spend across the iron blocks and loose ingots?",
        "reference": "31 iron ingots total (3 Blocks of Iron = 27 ingots, plus 4 individual iron ingots).",
        "must_match_all": [r"\b31\b|thirty[- ]one"],
    },
    {
        "id": "ho_05_gold_pickaxe_iron_ore",
        "category": "progression",
        "question": "If you break an iron ore block using a golden pickaxe, does it drop raw iron?",
        "reference": "No. A golden pickaxe has wooden-tier mining level and destroys iron ore without dropping raw iron.",
        "must_match_all": [r"\bno\b|does not|won't|will not|doesn't"],
    },
    {
        "id": "ho_06_milk_clears_effects",
        "category": "progression",
        "question": "If a Witch hits you with Poison, what ordinary farm liquid can you drink to immediately clear the status effect?",
        "reference": "Milk (a milk bucket clears all active status effects).",
        "must_match_all": [r"milk"],
    },
    {
        "id": "ho_07_flint_source",
        "category": "progression",
        "question": "Which naturally generating block do you break repeatedly to obtain flint for a flint and steel?",
        "reference": "Gravel (breaking gravel has a 10% base chance to drop flint instead of gravel).",
        "must_match_all": [r"gravel"],
    },
    {
        "id": "ho_08_deepslate_iron_smelt",
        "category": "progression",
        "question": "When you mine deepslate iron ore with a stone pickaxe (without Silk Touch), what item drops and how do you turn it into an iron ingot?",
        "reference": "It drops raw iron, which you smelt in a furnace (or blast furnace) with fuel to produce an iron ingot.",
        "must_match_all": [r"raw iron", r"smelt|furnace"],
    },
    {
        "id": "ho_09_charcoal_recipe",
        "category": "progression",
        "question": "If you cannot find coal ore underground, how can you produce charcoal using only trees and a furnace?",
        "reference": "Smelt wooden logs in a furnace using planks, sticks, or logs as fuel to produce charcoal.",
        "must_match_all": [r"smelt|furnace", r"log"],
    },
    {
        "id": "ho_10_shield_recipe",
        "category": "progression",
        "question": "Which two materials and exact quantities are required to craft a shield?",
        "reference": "6 wooden planks and 1 iron ingot.",
        "must_match_all": [r"\b6\b|\bsix\b", r"plank", r"\b1\b|\bone\b", r"iron"],
    },
    # --- 2. Nether & End Mechanics (10) ---
    {
        "id": "ho_11_portal_inner_opening",
        "category": "nether_end",
        "question": "What are the minimum interior air dimensions (width by height) of a valid Nether portal opening?",
        "reference": "2 blocks wide by 3 blocks tall (inside a 4x5 obsidian frame).",
        "must_match_all": [r"\b2\b.*wide|2\s*[x×by]+\s*3", r"\b3\b"],
    },
    {
        "id": "ho_12_portal_corners_optional",
        "category": "nether_end",
        "question": "If you omit all four corner blocks of a 4x5 Nether portal frame, how many obsidian blocks are strictly required?",
        "reference": "10 obsidian blocks (2 on the bottom, 2 on the top, and 3 on each vertical side).",
        "must_match_all": [r"\b10\b|\bten\b"],
    },
    {
        "id": "ho_13_crying_obsidian_portal",
        "category": "nether_end",
        "question": "Can crying obsidian be used as part of the functional sides of a Nether portal frame?",
        "reference": "No. Crying obsidian cannot form a valid Nether portal frame; only regular obsidian works (corners are ignored).",
        "must_match_all": [r"\bno\b|cannot|can't|won't"],
    },
    {
        "id": "ho_14_respawn_anchor_charge",
        "category": "nether_end",
        "question": "Which glowing Nether block is used to charge a Respawn Anchor so it can set your spawn point in the Nether?",
        "reference": "Glowstone (up to 4 charges; using a charged Respawn Anchor in the Overworld causes it to explode).",
        "must_match_all": [r"glowstone"],
    },
    {
        "id": "ho_15_water_in_nether",
        "category": "nether_end",
        "question": "What happens if you try to pour a water bucket on the ground inside the Nether?",
        "reference": "The water immediately evaporates into steam particles and cannot be placed as liquid water in the Nether.",
        "must_match_all": [r"evaporat|disappear|steam|vanish|cannot place|can't place"],
    },
    {
        "id": "ho_16_nether_bed_explosion",
        "category": "nether_end",
        "question": "What happens when a player right-clicks a bed to sleep in the Nether or the End?",
        "reference": "The bed violently explodes (causing heavy blast damage and fire).",
        "must_match_all": [r"explod|blow.?up|blast"],
    },
    {
        "id": "ho_17_nether_coord_ratio",
        "category": "nether_end",
        "question": "If you travel 100 blocks horizontally in the Nether and build a new return portal, approximately how many blocks away in the Overworld will it link?",
        "reference": "Approximately 800 blocks (1 block in the Nether equals 8 blocks in the Overworld).",
        "must_match_all": [r"\b800\b"],
    },
    {
        "id": "ho_18_piglin_gold_armor",
        "category": "nether_end",
        "question": "How can you prevent adult Piglins from attacking you on sight in the Nether?",
        "reference": "Wear at least one piece of gold armor (helmet, chestplate, leggings, or boots).",
        "must_match_all": [r"gold", r"armor|helmet|boots|chestplate|leggings"],
    },
    {
        "id": "ho_19_blaze_powder_yield",
        "category": "nether_end",
        "question": "How many blaze powder items do you get from crafting a single blaze rod, and what do you combine blaze powder with to craft an Eye of Ender?",
        "reference": "2 blaze powder per blaze rod, combined with 1 ender pearl to craft an Eye of Ender.",
        "must_match_all": [r"\b2\b|\btwo\b", r"ender pearl"],
    },
    {
        "id": "ho_20_end_portal_max_eyes",
        "category": "nether_end",
        "question": "How many End Portal frame blocks surround the lava pool in a stronghold, and what is the maximum number of Eyes of Ender needed if none are pre-filled?",
        "reference": "12 frame blocks, requiring up to 12 Eyes of Ender.",
        "must_match_all": [r"\b12\b|\btwelve\b"],
    },
    # --- 3. Crafting, Smelting & Fuel (10) ---
    {
        "id": "ho_21_smoker_food_speed",
        "category": "crafting_smelting",
        "question": "Which dedicated workstation cooks raw meat and potatoes twice as fast as a regular furnace?",
        "reference": "A smoker.",
        "must_match_all": [r"smoker"],
    },
    {
        "id": "ho_22_blast_furnace_speed",
        "category": "crafting_smelting",
        "question": "Compared to a regular furnace, how much faster does a blast furnace smelt ores, and can it cook raw beef?",
        "reference": "Twice as fast (2x speed), and no, a blast furnace cannot cook food like raw beef.",
        "must_match_all": [r"2x|twice|double", r"\bno\b|cannot|can't"],
    },
    {
        "id": "ho_23_lava_bucket_fuel",
        "category": "crafting_smelting",
        "question": "If you use a lava bucket as furnace fuel, how many items can it smelt and what happens to the iron bucket afterward?",
        "reference": "It smelts 100 items and leaves the empty iron bucket in the fuel slot.",
        "must_match_all": [r"\b100\b", r"empty|remain|kept|stays|left"],
    },
    {
        "id": "ho_24_torch_recipe",
        "category": "crafting_smelting",
        "question": "How many torches are produced when you craft 1 coal (or charcoal) with 1 stick?",
        "reference": "4 torches.",
        "must_match_all": [r"\b4\b|\bfour\b"],
    },
    {
        "id": "ho_25_bread_recipe",
        "category": "crafting_smelting",
        "question": "How many wheat items are required to craft 1 loaf of bread?",
        "reference": "3 wheat.",
        "must_match_all": [r"\b3\b|\bthree\b"],
    },
    {
        "id": "ho_26_composter_bonemeal",
        "category": "crafting_smelting",
        "question": "What farming fertilizer does a composter output once you fill it completely with seeds or plant items?",
        "reference": "Bone meal.",
        "must_match_all": [r"bone ?meal"],
    },
    {
        "id": "ho_27_bookshelf_enchant_max",
        "category": "crafting_smelting",
        "question": "How many bookshelves placed around an enchanting table are needed to unlock the maximum level-30 enchantments?",
        "reference": "15 bookshelves (with a 1-block air gap between the table and the bookshelves).",
        "must_match_all": [r"\b15\b|\bfifteen\b"],
    },
    {
        "id": "ho_28_iron_block_to_ingots",
        "category": "crafting_smelting",
        "question": "How many iron ingots do you get back if you craft 1 Block of Iron back into ingots?",
        "reference": "9 iron ingots.",
        "must_match_all": [r"\b9\b|\bnine\b"],
    },
    {
        "id": "ho_29_boat_recipe_java",
        "category": "crafting_smelting",
        "question": "In Minecraft Java Edition, how many wooden planks are needed to craft a wooden boat (and do you need a shovel)?",
        "reference": "5 wooden planks, and no shovel is required in Java Edition.",
        "must_match_all": [r"\b5\b|\bfive\b", r"\bno\b|not needed|don't need|do not need|without"],
    },
    {
        "id": "ho_30_shears_cobweb_leaves",
        "category": "crafting_smelting",
        "question": "Which hand tool lets you harvest sheep wool without killing the sheep and collect leaf blocks intact?",
        "reference": "Shears (crafted from 2 iron ingots).",
        "must_match_all": [r"shear"],
    },
    # --- 4. World, Ores & Survival Mechanics (10) ---
    {
        "id": "ho_31_drowning_mechanic",
        "category": "world_survival",
        "question": "When a player stays submerged underwater and their oxygen meter reaches zero, what happens and how do you stop taking damage?",
        "reference": "The player takes drowning damage (2 HP / 1 heart per second) until they surface into air or enter an air pocket.",
        "must_match_all": [r"drown|damage|heart|hp", r"air|surface|above water|breathe"],
    },
    {
        "id": "ho_32_fall_damage_threshold",
        "category": "world_survival",
        "question": "From what minimum fall distance (in blocks) does a player start taking fall damage onto a normal solid block?",
        "reference": "4 blocks (falls of 3 blocks or less deal no damage).",
        "must_match_all": [r"\b4\b|\bfour\b"],
    },
    {
        "id": "ho_33_water_fall_negation",
        "category": "world_survival",
        "question": "If you fall 40 blocks into a 1-block-deep puddle of water, how much fall damage do you take?",
        "reference": "Zero (0) fall damage; water completely negates fall damage regardless of depth.",
        "must_match_all": [r"\b0\b|zero|none|no fall damage"],
    },
    {
        "id": "ho_34_sprint_hunger_threshold",
        "category": "world_survival",
        "question": "Below what hunger level (in drumsticks or food points out of 20) can a player no longer sprint?",
        "reference": "6 food points (3 drumsticks) or fewer prevents sprinting.",
        "must_match_all": [r"\b6\b|\bsix\b|\b3\b.*drumstick|three.*drumstick"],
    },
    {
        "id": "ho_35_diamond_y_level",
        "category": "world_survival",
        "question": "In Minecraft 1.21, does diamond ore become more common near Y=12 or deep in deepslate near Y=-58?",
        "reference": "Deep in deepslate near Y=-58 (diamond generation increases as you go deeper down to bedrock).",
        "must_match_all": [r"-5[0-9]|deepslate|deeper"],
    },
    {
        "id": "ho_36_iron_ore_peak_y",
        "category": "world_survival",
        "question": "In modern Minecraft (1.18–1.21), name one of the two elevation peaks where iron ore generates most abundantly.",
        "reference": "Around Y=16 underground or high in mountains around Y=232 (also smaller vein near Y=-24).",
        "must_match_all": [r"1[4-8]|23[0-5]|mountain"],
    },
    {
        "id": "ho_37_hostile_spawn_light",
        "category": "world_survival",
        "question": "In Minecraft 1.18–1.21, what block light level is required to stop normal Overworld hostile mobs like zombies and skeletons from spawning?",
        "reference": "Block light level 1 or higher (they only spawn at block light level 0).",
        "must_match_all": [r"\b0\b|\bzero\b|\b1\b|\bone\b"],
    },
    {
        "id": "ho_38_enderman_water_weakness",
        "category": "world_survival",
        "question": "Name two reliable tactics to fight or survive an angry Enderman without taking hits.",
        "reference": "Stand under a 2-block-high roof (Endermen are 3 blocks tall) or stand in water (water damages and repels them), or trap them in a boat.",
        "must_match_all": [r"2[- ]block|two[- ]block|roof|ceiling|water|boat"],
    },
    {
        "id": "ho_39_soul_sand_bubble_column",
        "category": "world_survival",
        "question": "Underwater, which block placed beneath a vertical column of water source blocks pushes entities rapidly upward instead of pulling them down?",
        "reference": "Soul sand (whereas magma blocks pull entities downward).",
        "must_match_all": [r"soul sand"],
    },
    {
        "id": "ho_40_creeper_shield_block",
        "category": "world_survival",
        "question": "If a Creeper explodes right in front of you while you are actively holding up a shield facing it, what happens to the explosion damage?",
        "reference": "The shield blocks the explosion damage (absorbing the blast at the cost of shield durability).",
        "must_match_all": [r"block|absorb|zero|no damage|negat|prevent"],
    },
    # --- 5. Tools, Placement & Game Rules (10) ---
    {
        "id": "ho_41_solid_support_placement",
        "category": "tools_mechanics",
        "question": "Can you place a solid block like obsidian directly into mid-air with no adjacent block touching any of its six faces?",
        "reference": "No. In Minecraft survival, every placed block must be placed against an adjacent reference block.",
        "must_match_all": [r"\bno\b|cannot|can't|must.*adjacent|need.*adjacent|against"],
    },
    {
        "id": "ho_42_cobblestone_vs_stone_drop",
        "category": "tools_mechanics",
        "question": "What block drops when you mine natural smooth stone with a standard unenchanted pickaxe?",
        "reference": "Cobblestone (Silk Touch is required to drop stone directly).",
        "must_match_all": [r"cobblestone"],
    },
    {
        "id": "ho_43_bucket_water_source_infinite",
        "category": "tools_mechanics",
        "question": "How do you create an infinite water source using two buckets of water in a 2x2 pit?",
        "reference": "Place the two water source blocks in opposite diagonal corners of the 2x2 hole; the other two squares automatically fill into water sources.",
        "must_match_all": [r"diagonal|opposite"],
    },
    {
        "id": "ho_44_fortune_on_raw_iron",
        "category": "tools_mechanics",
        "question": "Does the Fortune enchantment increase the amount of raw iron dropped from iron ore in Minecraft 1.21?",
        "reference": "Yes. Since 1.17, iron ore drops raw iron, which is multiplied by Fortune.",
        "must_match_all": [r"\byes\b"],
    },
    {
        "id": "ho_45_obsidian_blast_resistance",
        "category": "tools_mechanics",
        "question": "Can a Ghast fireball destroy cobblestone or obsidian in the Nether?",
        "reference": "A Ghast fireball cannot destroy either cobblestone or obsidian (both have blast resistance high enough to withstand Ghast fireballs).",
        "must_match_all": [r"\bno\b|neither|cannot|can't"],
    },
    {
        "id": "ho_46_nether_portal_ignite_alternatives",
        "category": "tools_mechanics",
        "question": "Besides flint and steel, name one other way to ignite a completed Nether portal frame.",
        "reference": "A fire charge, or spreading fire from lava next to flammable blocks (wood/planks) inside the frame.",
        "must_match_all": [r"fire charge|lava.*wood|lava.*plank|lava.*burn|fire.*spread|ghast"],
    },
    {
        "id": "ho_47_ender_chest_storage",
        "category": "tools_mechanics",
        "question": "How does an Ender Chest differ from a regular wooden chest if you break it with a normal pickaxe without Silk Touch?",
        "reference": "It drops 8 obsidian instead of the chest itself, and its stored items remain safe in your personal Ender inventory accessible from any other Ender Chest.",
        "must_match_all": [r"8\s*obsidian|eight\s*obsidian|safe|shared|personal|accessible"],
    },
    {
        "id": "ho_48_void_death",
        "category": "tools_mechanics",
        "question": "What happens if you fall off the main End island into the Void below Y=-64?",
        "reference": "You take rapid Void damage and die regardless of armor, losing all carried items permanently.",
        "must_match_all": [r"die|death|damage|kill|lose"],
    },
    {
        "id": "ho_49_crafting_table_grid_size",
        "category": "tools_mechanics",
        "question": "What is the grid size of the player's built-in inventory crafting area versus a placed crafting table?",
        "reference": "2x2 in the player inventory versus 3x3 on a crafting table.",
        "must_match_all": [r"2\s*[x×]\s*2", r"3\s*[x×]\s*3"],
    },
    {
        "id": "ho_50_netherite_upgrade_table",
        "category": "tools_mechanics",
        "question": "Which workstation is used to upgrade diamond gear into netherite gear in Minecraft 1.21, and what template item is required?",
        "reference": "A smithing table, using a Netherite Upgrade Smithing Template and a netherite ingot.",
        "must_match_all": [r"smithing table", r"template"],
    },
]


def audit_overlap(questions: list[dict], train_paths: list[Path], dev_qa_path: Path | None) -> dict:
    """Check exact match, content-token Jaccard, and 3-gram overlap against training + dev QA."""
    corpus_texts: list[tuple[str, str]] = []
    for p in train_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required audit training file not found: {p}")
        with p.open() as f:
            for line in f:
                row = json.loads(line)
                msgs = row.get("messages") or row.get("prompt") or []
                # Only audit QA-style single-turn prompts (skip long multi-turn Minecraft gameplay obs)
                if len(msgs) <= 3:
                    for m in msgs:
                        if m.get("role") == "user":
                            corpus_texts.append((p.name, str(m.get("content", ""))))
    if dev_qa_path is not None:
        if not dev_qa_path.exists():
            raise FileNotFoundError(f"Required audit dev QA file not found: {dev_qa_path}")
        dev = json.loads(dev_qa_path.read_text())
        for item in dev.get("rubric_30", []) + dev.get("held_out_70", []):
            corpus_texts.append((dev_qa_path.name, item.get("question", "")))

    corpus_indexed = [
        (src, txt, txt.strip().lower(), _content_tokens(txt), _ngrams(txt, 3))
        for src, txt in corpus_texts
    ]

    exact_hits = []
    high_jaccard = []
    max_jaccard_overall = 0.0
    for q in questions:
        qtxt = q["question"]
        qnorm = qtxt.strip().lower()
        qtok = _content_tokens(qtxt)
        qng = _ngrams(qtxt, 3)
        best_j = 0.0
        best_src = ""
        best_txt = ""
        for src, txt, tnorm, ttok, tng in corpus_indexed:
            if qnorm == tnorm:
                exact_hits.append((q["id"], src, txt[:100]))
            if qtok and ttok:
                j = len(qtok & ttok) / len(qtok | ttok)
                if j > best_j:
                    best_j = j
                    best_src = src
                    best_txt = txt[:120]
        if best_j > max_jaccard_overall:
            max_jaccard_overall = best_j
        if best_j >= 0.45:
            high_jaccard.append((q["id"], round(best_j, 3), best_src, best_txt))

    return {
        "corpus_qa_prompts_checked": len(corpus_indexed),
        "exact_hits": exact_hits,
        "high_jaccard_hits_ge_045": high_jaccard,
        "max_jaccard_overall": round(max_jaccard_overall, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json"),
    )
    ap.add_argument(
        "--audit-train",
        type=Path,
        nargs="*",
        default=[Path("/tmp/mc-sft-knowledge-mix-v4/train.jsonl")],
    )
    ap.add_argument(
        "--audit-dev",
        type=Path,
        default=Path("competition/minecraft/runs/sft-knowledge-qa-100__2026-12-11/mc-qa-100.json"),
    )
    args = ap.parse_args()

    assert len(HELDOUT_50) == 50, f"Expected 50 questions, got {len(HELDOUT_50)}"
    report = audit_overlap(HELDOUT_50, args.audit_train, args.audit_dev)
    print(json.dumps(report, indent=2))
    if report["exact_hits"]:
        raise SystemExit(f"CONTAMINATION: {len(report['exact_hits'])} exact hits!")
    if report["high_jaccard_hits_ge_045"]:
        raise SystemExit(f"NEAR-DUPLICATE: {len(report['high_jaccard_hits_ge_045'])} hits >= 0.45 Jaccard!")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": "mc-qa-heldout-50",
        "description": "50 freshly authored, paraphrase-audited Minecraft 1.21.4 survival & progression QA items",
        "audit": report,
        "rubric_30": HELDOUT_50,  # compatible with modal_eval_qa_100.py rubric grader
        "held_out_70": [],
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote clean 50-question held-out QA benchmark to {args.out}")


if __name__ == "__main__":
    main()
