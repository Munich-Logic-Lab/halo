"""Tasks: where an episode starts and what it is scored on.

Every task is a slice of one tree that ends with the Ender Dragon dead. `beat_the_game` starts from nothing;
the others start partway up with a kit, so a training episode stays short. Milestones are authored here and
are the only thing the reward counts: the subgoals the model plans for itself earn nothing, so it cannot farm
reward with easy goals of its own.

Milestone checks read `stats`, which only grow, so an item that is spent later (a crafting table placed,
blaze rods turned into powder) still counts once obtained. Every backend keeps these counters:

    obtained:<item>     total ever added to the inventory: picked up, crafted, smelted or taken from a kit
    killed:<entity>     kills by the player
    entered:<dimension> 1 once the player has been in that dimension, including the start dimension
    deaths              player deaths
"""

from dataclasses import dataclass, field

from mcgame.checks import Check, validate_check
from mcgame.vocab import DIMENSIONS, normalize_name


@dataclass(frozen=True)
class Milestone:
    name: str
    check: Check
    weight: float


@dataclass(frozen=True)
class Task:
    id: str
    goal: str  # the root goal's text, as the model reads it
    check: Check  # the root goal's check; when it holds the episode ends with full reward
    milestones: tuple[Milestone, ...]
    max_turns: int
    dimension: str = "overworld"
    kit: dict[str, int] = field(default_factory=dict)
    armor: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dimension not in DIMENSIONS:
            raise ValueError(f"task {self.id}: dimension must be one of {DIMENSIONS}")
        validate_check(self.check)
        for milestone in self.milestones:
            validate_check(milestone.check)
            if milestone.weight <= 0:
                raise ValueError(f"task {self.id}: milestone {milestone.name} needs a positive weight")
        if any(normalize_name(name) != name for name in [*self.kit, *self.armor.values()]):
            raise ValueError(f"task {self.id}: kit and armor names must be canonical")


def _got(item: str, count: int = 1) -> Check:
    return {"stat": {f"obtained:{item}": count}}


def _entered(dimension: str) -> Check:
    return {"stat": {f"entered:{dimension}": 1}}


def _got_any(items: tuple[str, ...], count: int = 1) -> Check:
    """At least `count` of any one of `items`; counts of different items are not summed."""
    return {"any": [_got(item, count) for item in items]}


_WOODS = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak")
_LOGS = tuple(f"{wood}_log" for wood in _WOODS)
_PLANKS = tuple(f"{wood}_planks" for wood in _WOODS)
_DRAGON_DEAD = {"stat": {"killed:ender_dragon": 1}}

_TREE = (
    Milestone("logs", _got_any(_LOGS), 0.25),
    Milestone("planks", _got_any(_PLANKS, 4), 0.25),
    Milestone("sticks", _got("stick", 4), 0.25),
    Milestone("wooden_pickaxe", _got("wooden_pickaxe"), 1.0),
    Milestone("cobblestone", _got("cobblestone", 3), 0.25),
    Milestone("stone_pickaxe", _got("stone_pickaxe"), 1.0),
    Milestone("raw_iron", _got("raw_iron", 3), 0.25),
    Milestone("iron_ingots", _got("iron_ingot", 3), 1.0),
    Milestone("iron_pickaxe", _got("iron_pickaxe"), 1.0),
    Milestone("obsidian", _got("obsidian", 10), 2.0),
    Milestone("nether", _entered("nether"), 2.0),
    Milestone("blaze_rods", _got("blaze_rod", 6), 2.0),
    Milestone("ender_pearls", _got("ender_pearl", 12), 2.0),
    Milestone("eyes_of_ender", _got("ender_eye", 12), 2.0),
    Milestone("end", _entered("end"), 3.0),
    Milestone("dragon", _DRAGON_DEAD, 5.0),
)


def _slice(*names: str) -> tuple[Milestone, ...]:
    by_name = {milestone.name: milestone for milestone in _TREE}
    return tuple(by_name[name] for name in names)


_FIGHTER_KIT = {"iron_sword": 1, "iron_pickaxe": 1, "bread": 16, "cobblestone": 32}
_IRON_ARMOR = {"head": "iron_helmet", "chest": "iron_chestplate", "legs": "iron_leggings", "feet": "iron_boots"}

TASKS = {
    task.id: task
    for task in (
        Task("beat_the_game", "Kill the Ender Dragon.", _DRAGON_DEAD, _TREE, max_turns=400),
        Task(
            "wood_age",
            "Craft a wooden pickaxe.",
            _got("wooden_pickaxe"),
            _slice("logs", "planks", "sticks", "wooden_pickaxe"),
            max_turns=20,
        ),
        Task(
            "stone_age",
            "Craft a stone pickaxe.",
            _got("stone_pickaxe"),
            _slice("cobblestone", "stone_pickaxe"),
            max_turns=20,
            kit={"wooden_pickaxe": 1, "stick": 4},
        ),
        Task(
            "smelting",
            "Smelt 3 iron ingots.",
            _got("iron_ingot", 3),
            _slice("raw_iron", "iron_ingots"),
            max_turns=25,
            kit={"stone_pickaxe": 1, "furnace": 1, "coal": 4},
        ),
        Task(
            "iron_age",
            "Craft an iron pickaxe.",
            _got("iron_pickaxe"),
            _slice(
                "logs",
                "planks",
                "sticks",
                "wooden_pickaxe",
                "cobblestone",
                "stone_pickaxe",
                "raw_iron",
                "iron_ingots",
                "iron_pickaxe",
            ),
            max_turns=60,
        ),
        Task(
            "into_the_nether",
            "Build a nether portal and enter the Nether.",
            _entered("nether"),
            _slice("obsidian", "nether"),
            max_turns=60,
            kit={"diamond_pickaxe": 1, "iron_pickaxe": 1, "flint_and_steel": 1, "water_bucket": 1, "bread": 8},
        ),
        Task(
            "blaze_hunt",
            "Collect 6 blaze rods.",
            _got("blaze_rod", 6),
            _slice("blaze_rods"),
            max_turns=60,
            dimension="nether",
            kit=_FIGHTER_KIT,
            armor=_IRON_ARMOR,
        ),
        Task(
            "pearl_hunt",
            "Collect 12 ender pearls.",
            _got("ender_pearl", 12),
            _slice("ender_pearls"),
            max_turns=60,
            kit=_FIGHTER_KIT,
            armor=_IRON_ARMOR,
        ),
        Task(
            "find_the_end",
            "Find the stronghold and enter the End.",
            _entered("end"),
            _slice("end"),
            max_turns=80,
            kit={**_FIGHTER_KIT, "ender_eye": 12},
            armor=_IRON_ARMOR,
        ),
        Task(
            "dragon_fight",
            "Kill the Ender Dragon.",
            _DRAGON_DEAD,
            _slice("dragon"),
            max_turns=60,
            dimension="end",
            kit={**_FIGHTER_KIT, "diamond_sword": 1, "bow": 1, "arrow": 64},
            armor=_IRON_ARMOR,
        ),
    )
}


def get_task(task_id: str) -> Task:
    """Return the task with this id. Raises KeyError naming the known ids on a miss."""
    if task_id not in TASKS:
        raise KeyError(f"unknown task {task_id!r}; known: {', '.join(sorted(TASKS))}")
    return TASKS[task_id]
