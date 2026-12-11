"""Build survival-filtered Minecraft knowledge QA rows in Halo's SFT warm-start schema.

Downloads and filters public, ungated Minecraft QA datasets on HuggingFace:
  - Delta-Vector/Hydrus-Minecraft-QA (deduplicated_deslopped_analyzed.jsonl)
  - Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset (minecraft_instruction_dataset.json)
and combines them with deterministic 1.21.4 survival/recipe/portal-casting QA rows.
Output matches `halo_env/build_sft_dataset.py` so it mixes cleanly into `deploy/modal_sft.py`.

    PYTHONPATH=competition/minecraft python3.12 competition/minecraft/halo_env/build_knowledge_sft.py \\
        --cache-dir /tmp/mc-knowledge-cache --out /tmp/mc-knowledge-sft --max-hf-rows 2000

    # Or mix directly with an existing mcgame trajectory SFT dataset (25% QA / 75% gameplay):
    PYTHONPATH=competition/minecraft python3.12 competition/minecraft/halo_env/build_knowledge_sft.py \\
        --cache-dir /tmp/mc-knowledge-cache --mix-with /tmp/mc-sft-v2 --qa-ratio 0.25 \\
        --out /tmp/mc-sft-mixed
"""

import argparse
import hashlib
import json
import logging
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

from halo_env.build_sft_dataset import REASONING_EFFORT
from mcgame.actions import TOOL_SCHEMAS

logger = logging.getLogger(__name__)

HYDRUS_URL = (
    "https://huggingface.co/datasets/Delta-Vector/Hydrus-Minecraft-QA/resolve/main/"
    "deduplicated_deslopped_analyzed.jsonl"
)
AIWENSILE_URL = (
    "https://huggingface.co/datasets/Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset/resolve/main/"
    "minecraft_instruction_dataset.json"
)

QA_SYSTEM_PROMPT = (
    "You are a Minecraft Java Edition 1.21.4 survival expert. Answer concisely and accurately about "
    "vanilla survival mechanics, crafting recipes, smelting, tool tiers, mobs, the Nether, and the End."
)

# Reject Education Edition, version changelogs, non-survival modes, mods, and off-topic cosmetics/redstone.
REJECT_PATTERNS = re.compile(
    r"\b("
    r"education edition|element constructor|material reducer|compound creator|lab table|isotope|"
    r"changelog|pre-release|snapshot|beta 1\.|alpha 1\.|indev|infdev|classic 0\.|"
    r"java edition 1\.\d+|bedrock edition|pocket edition|xbox|playstation|nintendo|console edition|"
    r"alpha v\d|beta v\d|when was|which update|what version|added in|removed in|placeholder texture|"
    r"searge|dinnerbone|minecart with furnace|furnace array|item sorting|silverfish|libraries|library|"
    r"command blocks?|/give|/summon|/tp|/gamemode|creative mode|adventure mode|spectator mode|"
    r"banners?|fireworks?|music discs?|jukebox|redstone|observers?|hoppers?|"
    r"pistons?|shulkers?|elytra|beacons?|conduits?|tridents?|turtles?|axolotls?|sniffers?|"
    r"armadillos?|breeze|trial chambers?|warden|sculk|allays?|frogs?|goats?|pandas?|foxes?|bees?|honey|"
    r"copper bulb|mace|wind charge|villagers?|trades?|trading|emeralds?|enchant\w*|anvils?|"
    r"brewing|potions?|cauldrons?|looms?|cartography|mansions?|jails?|pillagers?|raids?|"
    r"monuments?|guardians?|farmland|seeds?|crops?|cows?|pigs?|sheep|chickens?|horses?|wolves?|"
    r"pufferfish|tropical fish|axolotl|historical|previous versions?|data values?|entity data|"
    r"jeb|notch|cheat codes?|sound|volume slider|3d item|"
    r"datapacks?|resource packs?|shaders?|modpacks?|optifine|forge|fabric|realms?|servers?"
    r")\b",
    re.IGNORECASE,
)

# Keep rows whose QUESTION directly targets the Ender Dragon survival progression path.
SURVIVAL_PATTERNS = re.compile(
    r"\b("
    r"oak_log|wooden planks?|oak planks?|crafting table|wooden pickaxe|stone pickaxe|iron pickaxe|"
    r"diamond pickaxe|pickaxes?|cobblestone|coal ore|charcoal|raw iron|iron ore|iron ingots?|"
    r"furnaces?|smelt\w*|water buckets?|lava buckets?|buckets?|obsidian|flint and steel|"
    r"nether portals?|nether fortress|blazes?|blaze rods?|blaze powder|enderm[ae]n|"
    r"ender pearls?|eyes? of ender|strongholds?|end portals?|ender dragon|"
    r"iron sword|iron armor|iron helmet|iron chestplate|iron leggings|iron boots|shields?|"
    r"drown\w*|zombies?|skeletons?|creepers?|lava"
    r")\b",
    re.IGNORECASE,
)

_HTML_OR_WIKI_NOISE = re.compile(r"<[a-z/][^>]*>|\{\{|\[\[|https?://", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


# Verified 1.21.4 survival QA directly targeting observed hallucinations and into_the_nether gaps.
CURATED_SURVIVAL_QA: tuple[tuple[str, str], ...] = (
    (
        "Is there oil in vanilla Minecraft?",
        "No. Vanilla Minecraft has no oil, petroleum, or oil buckets. Valid furnace fuels are coal, "
        "charcoal, wooden planks, logs, sticks, coal blocks, blaze rods, and lava buckets.",
    ),
    (
        "What fuels work in a Minecraft furnace?",
        "Coal and charcoal each smelt 8 items. Wooden planks and logs smelt 1.5 items each, sticks smelt "
        "0.5 items, blaze rods smelt 12 items, a coal block smelts 80 items, and a lava bucket smelts 100 items. "
        "Oil does not exist in vanilla Minecraft.",
    ),
    (
        "What is the crafting recipe for oak planks and sticks?",
        "1 oak_log crafts 4 oak_planks (no crafting table needed). 2 oak_planks craft 4 sticks.",
    ),
    (
        "How do you craft a crafting table?",
        "Place 4 planks of any wood type (such as 4 oak_planks) in a 2x2 grid to craft 1 crafting_table.",
    ),
    (
        "How do you craft a wooden pickaxe?",
        "At a crafting table, combine 3 planks (such as 3 oak_planks) and 2 sticks to craft 1 wooden_pickaxe.",
    ),
    (
        "How do you craft a stone pickaxe?",
        "At a crafting table, combine 3 cobblestone and 2 sticks to craft 1 stone_pickaxe. You need a wooden "
        "pickaxe or better to mine stone and get cobblestone.",
    ),
    (
        "How do you craft a furnace?",
        "At a crafting table, arrange 8 cobblestone in a ring (leaving the center empty) to craft 1 furnace.",
    ),
    (
        "How do you get iron ingots from iron ore?",
        "Mine iron_ore with a stone_pickaxe or better to collect raw_iron (a wooden pickaxe destroys iron ore "
        "without dropping it). Then place raw_iron and fuel (such as coal or planks) in a furnace to smelt iron_ingot.",
    ),
    (
        "How do you craft an iron pickaxe?",
        "At a crafting table, combine 3 iron_ingot and 2 sticks to craft 1 iron_pickaxe.",
    ),
    (
        "How do you craft a bucket?",
        "At a crafting table, combine 3 iron_ingot in a V shape to craft 1 empty bucket.",
    ),
    (
        "How do you craft flint and steel?",
        "Combine 1 iron_ingot and 1 flint to craft 1 flint_and_steel. Flint drops when you mine gravel blocks.",
    ),
    (
        "How do you craft an iron sword?",
        "At a crafting table, combine 2 iron_ingot and 1 stick to craft 1 iron_sword.",
    ),
    (
        "How do you craft a full set of iron armor?",
        "At a crafting table you need 24 iron_ingot total: iron_helmet (5), iron_chestplate (8), "
        "iron_leggings (7), and iron_boots (4).",
    ),
    (
        "How do you craft a shield?",
        "At a crafting table, combine 6 planks and 1 iron_ingot to craft 1 shield.",
    ),
    (
        "How do you craft torches?",
        "Combine 1 coal (or 1 charcoal) above 1 stick to craft 4 torches.",
    ),
    (
        "Which pickaxe tier is needed to mine each ore and block?",
        "Bare hands break logs, dirt, sand, and gravel. A wooden_pickaxe mines stone and coal_ore. "
        "A stone_pickaxe mines iron_ore and lapis_ore. An iron_pickaxe mines diamond_ore, gold_ore, "
        "redstone_ore, and emerald_ore. Only a diamond_pickaxe or netherite_pickaxe can mine obsidian.",
    ),
    (
        "Can an iron pickaxe mine obsidian?",
        "No. An iron_pickaxe breaks obsidian very slowly and drops nothing. You either need a diamond_pickaxe "
        "to mine obsidian, or you cast the Nether portal frame directly using a water_bucket and lava sources.",
    ),
    (
        "How do you build a Nether portal without a diamond pickaxe?",
        "Find a surface lava pool and water. Fill an iron bucket with water (water_bucket). Build a simple "
        "dirt or cobblestone mold for a 4-wide by 5-tall portal frame (at least 10 obsidian blocks, corners "
        "optional), place lava source blocks with a bucket, and pour water on them to turn each lava source "
        "into obsidian in place. Once the 2x3 interior frame is complete, light the inside with flint_and_steel.",
    ),
    (
        "What is the minimum size of a Nether portal?",
        "The portal interior must be at least 2 blocks wide and 3 blocks tall, surrounded by obsidian "
        "(10 obsidian blocks minimum if you skip the 4 corners, or 14 with corners). Light the bottom inside "
        "obsidian block with flint_and_steel.",
    ),
    (
        "What happens if water touches flowing lava versus a lava source block?",
        "Water hitting a lava source block creates obsidian. Water hitting flowing lava creates cobblestone. "
        "Always pour water onto stationary lava source blocks when casting a Nether portal.",
    ),
    (
        "How do you get blaze rods and blaze powder?",
        "In the Nether, find a Nether Fortress and kill blazes to collect blaze_rod (you need at least 6 "
        "blaze rods for 12 blaze powder). Craft 1 blaze_rod into 2 blaze_powder.",
    ),
    (
        "How do you craft Eyes of Ender and find the End portal?",
        "Combine 1 ender_pearl (dropped by endermen) and 1 blaze_powder to craft 1 ender_eye. You need "
        "about 12 eyes of ender. Throw an ender_eye in the Overworld to follow its flight direction to the "
        "stronghold, locate the End portal room, and fill all 12 empty portal frames with ender_eye.",
    ),
    (
        "How do you defeat the Ender Dragon?",
        "Enter the End portal with armor, a sword, a bow with arrows, food, and building blocks. First "
        "destroy the End Crystals on top of the obsidian pillars (they heal the dragon), then damage the "
        "dragon with arrows while it flies and melee attacks when it perches above the center fountain.",
    ),
    (
        "How do you restore health and hunger in Minecraft survival?",
        "Eat food items such as bread, cooked beef, cooked porkchop, or apples. Health regenerates naturally "
        "only when your hunger bar is at least 18 out of 20 (9 drumsticks).",
    ),
    (
        "What should you do when you are underwater and running low on air?",
        "Swim straight up to the surface immediately so your air bar refills to 20/20 before continuing any "
        "mining or movement. Drowning kills you and drops your inventory.",
    ),
    (
        "What is the fastest progression from spawning empty-handed to an iron pickaxe?",
        "1. Mine 3-4 logs. 2. Craft planks, sticks, a crafting_table, and a wooden_pickaxe. "
        "3. Mine 11 cobblestone (3 for a stone_pickaxe, 8 for a furnace). 4. Craft stone_pickaxe and furnace. "
        "5. Mine at least 1 coal_ore and 3 iron_ore (drops 3 raw_iron). 6. Smelt 3 raw_iron into 3 iron_ingot. "
        "7. Craft iron_pickaxe from 3 iron_ingot and 2 sticks.",
    ),
    (
        "What is the progression from an iron pickaxe to entering the Nether?",
        "Smelt 4 extra iron_ingot (3 for a bucket, 1 for flint_and_steel). Mine gravel until you get 1 flint "
        "and craft flint_and_steel. Craft a bucket, fill it with water, find a lava pool, cast a 10-obsidian "
        "Nether portal frame (2x3 interior) by applying water to lava sources, light the frame with "
        "flint_and_steel, and step into the purple portal.",
    ),
    (
        "Why did mining stone with bare hands give me nothing?",
        "Stone requires at least a wooden_pickaxe to drop cobblestone. Craft a wooden_pickaxe first.",
    ),
    (
        "Why did mining iron ore with a wooden pickaxe give me nothing?",
        "Iron ore requires at least a stone_pickaxe to drop raw_iron. Craft a stone_pickaxe from 3 cobblestone "
        "and 2 sticks first.",
    ),
    (
        "Can you make charcoal if you cannot find coal ore?",
        "Yes. Smelt any wooden log (such as oak_log) in a furnace using planks or another log as fuel to "
        "produce charcoal, which works identically to coal for smelting and crafting torches.",
    ),
    (
        "How do you cast a Nether portal in place with only iron gear and a bucket?",
        "You do NOT mine obsidian with an iron pickaxe. Instead, craft a bucket (3 iron_ingot), fill it "
        "with water, and find a lava pool. Place cobblestone or dirt blocks as a temporary mold for a "
        "4-wide by 5-tall frame (2x3 interior). Place lava source blocks into the mold one by one with a "
        "bucket and pour water onto each lava source block to cast it into obsidian in place. Repeat until "
        "all 10 frame blocks (2 bottom, 3 left, 3 right, 2 top; corners optional) are obsidian, then light "
        "the inside bottom obsidian block with flint_and_steel.",
    ),
    (
        "I have an iron pickaxe, a water bucket, and a lava pool. How do I get a Nether portal without diamonds?",
        "Cast the portal frame directly instead of mining obsidian: use cobblestone or dirt to form a "
        "portal mold next to the lava pool, place lava source blocks into the frame positions, and apply "
        "your water_bucket to turn each lava source block into obsidian in place. You need 10 obsidian blocks "
        "(a 2-wide by 3-tall interior opening), then ignite the inside with flint_and_steel.",
    ),
    (
        "Do I need a diamond pickaxe to enter the Nether in Minecraft speedruns?",
        "No. Speedrunners enter the Nether with only iron gear by bucket-casting: they fill a bucket with "
        "water, scoop lava source blocks from a lava pool into a temporary dirt or cobblestone mold, and "
        "pour water on each lava source to form the 10-obsidian portal frame in place, then light it with "
        "flint_and_steel.",
    ),
    (
        "Why do you never use an iron pickaxe to mine obsidian for a Nether portal?",
        "An iron pickaxe cannot harvest obsidian — it takes almost 10 seconds to break and drops nothing. "
        "Without a diamond pickaxe, always cast obsidian in place by pouring water onto stationary lava "
        "source blocks inside a portal mold.",
    ),
    (
        "How many blaze rods do you need for 12 Eyes of Ender?",
        "You need 6 blaze rods (NOT 12) and 12 ender pearls. Each blaze_rod crafts into 2 blaze_powder, "
        "so 6 blaze rods give 12 blaze_powder. Then combine 1 blaze_powder + 1 ender_pearl to craft 1 "
        "ender_eye (12 total).",
    ),
    (
        "What is the exact crafting recipe for an Eye of Ender?",
        "First craft 1 blaze_rod into 2 blaze_powder. Then combine 1 blaze_powder and 1 ender_pearl "
        "(shapeless, even in the 2x2 inventory grid) to craft 1 ender_eye. You do NOT combine a whole "
        "blaze rod directly with an ender pearl.",
    ),
    (
        "How much blaze powder does 1 blaze rod craft?",
        "1 blaze_rod crafts into 2 blaze_powder. Therefore 6 blaze rods produce 12 blaze_powder, enough "
        "to combine with 12 ender pearls to make 12 Eyes of Ender.",
    ),
    (
        "Can you craft an Eye of Ender directly from a blaze rod and an ender pearl?",
        "No. You must first craft the blaze_rod into blaze_powder (1 blaze_rod yields 2 blaze_powder), "
        "and then combine 1 blaze_powder with 1 ender_pearl to make 1 ender_eye.",
    ),
    (
        "What is the flint drop chance from mining gravel?",
        "Mining gravel has a 10% chance to drop flint instead of gravel. If a gravel block drops gravel, "
        "place it back down and mine it again until you get 1 flint for flint_and_steel.",
    ),
    (
        "How do you avoid dying to mobs and lava while preparing for the Nether?",
        "Craft iron armor and an iron_sword or shield before fighting skeletons, zombies, or creepers. "
        "Keep a water_bucket ready to extinguish fire or turn lava into obsidian, eat food whenever hunger "
        "drops below 18/20 so health regenerates, and never dig straight down into lava.",
    ),
    (
        "What pickaxe tier do you need to mine diamond ore?",
        "You need at least an iron pickaxe (iron_pickaxe) to mine diamond ore and get a diamond. "
        "A wooden pickaxe or stone pickaxe breaks diamond ore without dropping anything.",
    ),
    (
        "Can a stone pickaxe mine diamond ore?",
        "No. A stone pickaxe cannot harvest diamond ore — you must craft an iron pickaxe (3 iron ingots "
        "and 2 sticks) or better to mine diamond ore, gold ore, redstone ore, and emerald ore.",
    ),
    (
        "What is the lowest pickaxe tier that can mine stone and drop cobblestone?",
        "A wooden pickaxe (wooden_pickaxe) is the lowest tier that mines stone and drops cobblestone. "
        "Breaking stone with bare hands drops nothing.",
    ),
    (
        "How many planks craft a crafting table, and how many cobblestone craft a furnace?",
        "A crafting table requires 4 wooden planks in a 2x2 grid. A furnace requires 8 cobblestone "
        "arranged in a hollow ring in a 3x3 crafting table grid.",
    ),
    (
        "What happens when water touches a stationary lava source block versus flowing lava?",
        "When water touches a stationary lava source block, it turns into obsidian. When water touches "
        "flowing lava (non-source), it turns into cobblestone. When lava flows onto water, it forms stone.",
    ),
    (
        "How do you find a stronghold in Minecraft survival?",
        "Craft Eyes of Ender (1 blaze powder + 1 ender pearl each), then throw an Eye of Ender in the "
        "Overworld and follow the direction it flies. Keep throwing and following until an Eye dives "
        "downward into the ground, then dig down to reach the stronghold and its End Portal room.",
    ),
    (
        "Can you use a compass or F3 coordinates to find a stronghold?",
        "No. A compass points to your world spawn (or a lodestone), not a stronghold, and strongholds do "
        "not sit on fixed multiples of 100. You locate a stronghold by throwing Eyes of Ender and "
        "following where they fly until they dive underground.",
    ),
    (
        "What block drops flint and what is the drop rate?",
        "Gravel drops flint when mined, with a 10% (one in ten) base drop chance without Fortune. "
        "You combine 1 flint and 1 iron ingot to craft flint and steel.",
    ),
    (
        "How many blaze powder do you get from 1 blaze rod, and how many blaze rods make 12 Eyes of Ender?",
        "Crafting 1 blaze rod yields 2 blaze powder. Because each Eye of Ender takes 1 blaze powder and "
        "1 ender pearl, 12 Eyes of Ender require 6 blaze rods (giving 12 blaze powder) and 12 ender pearls.",
    ),
    (
        "Why must you destroy the End Crystals on the obsidian pillars before attacking the Ender Dragon?",
        "The End Crystals on top of the obsidian pillars continuously heal and regenerate the Ender "
        "Dragon's health. Destroy all End Crystals first so the dragon cannot heal while you fight it.",
    ),
)


def _normalize(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip()


def is_clean_survival_qa(question: str, answer: str) -> bool:
    """Return True if (question, answer) is concise, clean, survival-relevant, and free of wiki noise."""
    q = _normalize(question)
    a = _normalize(answer)
    if not (15 <= len(q) <= 300 and 50 <= len(a) <= 1000):
        return False
    if not q.endswith("?") or a.endswith("?"):
        return False
    combined = f"{q}\n{a}"
    if _HTML_OR_WIKI_NOISE.search(combined):
        return False
    if REJECT_PATTERNS.search(combined):
        return False
    return bool(SURVIVAL_PATTERNS.search(q))


def to_sft_row(question: str, answer: str, source: str, index: int) -> dict:
    """Format one QA pair in the exact schema `halo_env/build_sft_dataset.py` writes."""
    q = _normalize(question)
    a = _normalize(answer)
    digest = hashlib.sha256(f"{source}:{q}".encode()).hexdigest()[:12]
    return {
        "prompt": [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
        "tools": "[]",
        "reasoning_effort": REASONING_EFFORT,
        "task": "minecraft_qa",
        "seed": -1,
        "episode_id": f"qa_{source}_{digest}",
        "step": index,
    }


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    logger.info("downloading %s -> %s", url, dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def load_hydrus_pairs(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            conv = row.get("conversations") or []
            for idx in range(len(conv) - 1):
                if conv[idx].get("from") == "human" and conv[idx + 1].get("from") == "gpt":
                    pairs.append((str(conv[idx].get("value") or ""), str(conv[idx + 1].get("value") or "")))
    return pairs


def load_aiwensile_pairs(path: Path) -> list[tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []
    for item in data:
        inst = str(item.get("instruction") or "").strip()
        inp = str(item.get("input") or "").strip()
        out = str(item.get("output") or "").strip()
        question = f"{inst}\n{inp}".strip() if inp else inst
        if question and out:
            pairs.append((question, out))
    return pairs


def build_knowledge_rows(
    hydrus_pairs: list[tuple[str, str]],
    aiwensile_pairs: list[tuple[str, str]],
    max_hf_rows: int = 2000,
    seed: int = 42,
    curated_repeats: int = 3,
    exclude_questions: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """Filter, deduplicate, and combine curated + HuggingFace survival QA rows.

    Returns curated rows first followed by shuffled HuggingFace rows so downstream ratio slicing
    never drops curated survival knowledge.
    """
    seen: set[str] = set(exclude_questions or ())
    curated_rows: list[dict] = []
    for rep in range(curated_repeats):
        for idx, (q, a) in enumerate(CURATED_SURVIVAL_QA):
            curated_rows.append(to_sft_row(q, a, f"curated_r{rep}", idx))
            seen.add(_normalize(q).lower())

    candidates: list[tuple[str, str, str]] = []
    counts: Counter[str] = Counter()
    for source, pairs in (("hydrus", hydrus_pairs), ("aiwensile", aiwensile_pairs)):
        for q, a in pairs:
            counts[f"{source}_scanned"] += 1
            if not is_clean_survival_qa(q, a):
                continue
            key = _normalize(q).lower()
            if key in seen:
                counts["deduped"] += 1
                continue
            seen.add(key)
            candidates.append((source, q, a))
            counts[f"{source}_matched"] += 1

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:max_hf_rows]
    hf_rows = [to_sft_row(q, a, source, idx) for idx, (source, q, a) in enumerate(selected)]
    counts["curated_rows"] = len(curated_rows)
    counts["hf_rows_selected"] = len(hf_rows)
    counts["total_qa_rows"] = len(curated_rows) + len(hf_rows)

    # Keep curated rows first so mix_with_gameplay's slice retains 100% of curated survival QA.
    all_rows = [*curated_rows, *hf_rows]
    return all_rows, dict(counts)


def mix_with_gameplay(
    gameplay_dir: Path,
    qa_rows: list[dict],
    qa_ratio: float,
    out_dir: Path,
    seed: int = 42,
) -> dict:
    """Mix QA rows into an existing `build_sft_dataset.py` directory at `qa_ratio` of final train rows.

    Keeps a gameplay tool-calling row at the end of `train.jsonl` so `deploy/sft_row_check.py` still
    verifies tool-call completion masking on the last row.
    """
    train_in = gameplay_dir / "train.jsonl"
    test_in = gameplay_dir / "test.jsonl"
    current_tools = json.dumps(TOOL_SCHEMAS)
    gameplay_train = [
        {**json.loads(line), "tools": current_tools}
        for line in train_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not gameplay_train:
        raise ValueError(f"{train_in} has no rows")

    target_qa = round(len(gameplay_train) * qa_ratio / (1.0 - qa_ratio)) if 0.0 < qa_ratio < 1.0 else len(qa_rows)
    chosen_qa = qa_rows[:target_qa]
    # Reserve one gameplay row for the tail so sft_row_check.py checks a real tool-call row.
    last_gameplay = gameplay_train[-1]
    mixed = [*gameplay_train[:-1], *chosen_qa]
    random.Random(seed).shuffle(mixed)
    mixed.append(last_gameplay)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in mixed)
    if test_in.is_file():
        (out_dir / "test.jsonl").write_text(test_in.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "gameplay_train_rows": len(gameplay_train),
        "qa_rows_added": len(chosen_qa),
        "total_train_rows": len(mixed),
        "actual_qa_ratio": round(len(chosen_qa) / len(mixed), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build survival-filtered Minecraft QA SFT dataset.")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/mc-knowledge-cache"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-hf-rows", type=int, default=2000)
    parser.add_argument("--curated-repeats", type=int, default=3)
    parser.add_argument("--mix-with", type=Path, default=None, help="Existing build_sft_dataset.py dir to mix into")
    parser.add_argument("--qa-ratio", type=float, default=0.25, help="Share of QA rows when --mix-with is set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curated-only", action="store_true", help="Skip downloading HuggingFace datasets")
    parser.add_argument(
        "--exclude-benchmark",
        type=Path,
        default=None,
        help="Optional mc-qa-100.json path whose held_out_70 questions must be excluded from training",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    exclude_questions: set[str] = set()
    if args.exclude_benchmark is not None and args.exclude_benchmark.is_file():
        bench = json.loads(args.exclude_benchmark.read_text(encoding="utf-8"))
        for item in bench.get("held_out_70", []):
            exclude_questions.add(_normalize(item["question"]).lower())

    hydrus_pairs: list[tuple[str, str]] = []
    aiwensile_pairs: list[tuple[str, str]] = []
    if not args.curated_only:
        hydrus_path = _download_if_missing(HYDRUS_URL, args.cache_dir / "hydrus.jsonl")
        aiwensile_path = _download_if_missing(AIWENSILE_URL, args.cache_dir / "aiwensile.json")
        hydrus_pairs = load_hydrus_pairs(hydrus_path)
        aiwensile_pairs = load_aiwensile_pairs(aiwensile_path)

    qa_rows, stats = build_knowledge_rows(
        hydrus_pairs,
        aiwensile_pairs,
        max_hf_rows=args.max_hf_rows,
        seed=args.seed,
        curated_repeats=args.curated_repeats,
        exclude_questions=exclude_questions,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    if args.mix_with is not None:
        mix_stats = mix_with_gameplay(args.mix_with, qa_rows, args.qa_ratio, args.out, seed=args.seed)
        stats["mix"] = mix_stats
    else:
        with (args.out / "train.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in qa_rows)

    (args.out / "knowledge_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
