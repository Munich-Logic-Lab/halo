"""Tasks: what an episode is scored on.

Every episode starts as a new player does: in the overworld at the seed's spawn, with nothing, at whatever time the
world is at. The exception is the drills, which train only: they start with a kit of the items an earlier stage of the
tree yields, so a rollout spends its turns on the stage the kit leaves, and their milestones count only that stage.
No eval task has a kit. Tasks differ only in their root goal, a point on one tree that ends with the Ender Dragon
dead, and in their budget of game time: the world runs only while an action runs, so the budget measures play, not the model's
thinking. A turn cap bounds an episode's length in tokens and is set well above what the time budget allows. Milestones are authored here and are the only thing the reward counts: the subgoals the model
plans for itself earn nothing, so it cannot farm reward with easy goals of its own.

Milestone checks read `stats`, which only grow, so an item that is spent later (a crafting table placed,
blaze rods turned into powder) still counts once obtained. Every backend keeps these counters:

    obtained:<item>     total ever added to the inventory: picked up, crafted or smelted
    killed:<entity>     kills by the player
    entered:<dimension> 1 once the player has been in that dimension, the overworld from the start
    deaths              player deaths
"""

from dataclasses import dataclass, field

from mcgame.checks import Check, validate_check
from mcgame.vocab import normalize_name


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
    time_budget_s: float  # game seconds; the episode ends once they are used
    max_turns: int  # a safety bound on tokens per episode, not the task's limit
    kit: dict[str, int] = field(default_factory=dict)  # items the player starts with; not counted as obtained

    def __post_init__(self) -> None:
        validate_check(self.check)
        for milestone in self.milestones:
            validate_check(milestone.check)
            if milestone.weight <= 0:
                raise ValueError(f"task {self.id}: milestone {milestone.name} needs a positive weight")
        if self.time_budget_s <= 0 or self.max_turns < 1:
            raise ValueError(f"task {self.id}: needs a positive time budget and turn cap")
        if any(normalize_name(item) != item or count < 1 for item, count in self.kit.items()):
            raise ValueError(f"task {self.id}: kit items need canonical names and positive counts")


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


def _until(name: str) -> tuple[Milestone, ...]:
    """The tree's milestones up to and including `name`."""
    names = [milestone.name for milestone in _TREE]
    return _TREE[: names.index(name) + 1]


def _minutes(minutes: float) -> float:
    return minutes * 60


def _named(*names: str) -> tuple[Milestone, ...]:
    by_name = {milestone.name: milestone for milestone in _TREE}
    return tuple(by_name[name] for name in names)


TASKS = {
    task.id: task
    for task in (
        Task("wood_age", "Craft a wooden pickaxe.", _got("wooden_pickaxe"), _until("wooden_pickaxe"), _minutes(5), 60),
        Task("stone_age", "Craft a stone pickaxe.", _got("stone_pickaxe"), _until("stone_pickaxe"), _minutes(10), 80),
        Task("smelting", "Smelt 3 iron ingots.", _got("iron_ingot", 3), _until("iron_ingots"), _minutes(20), 120),
        Task("iron_age", "Craft an iron pickaxe.", _got("iron_pickaxe"), _until("iron_pickaxe"), _minutes(30), 160),
        Task(
            "into_the_nether",
            "Build a nether portal and enter the Nether.",
            _entered("nether"),
            _until("nether"),
            _minutes(60),
            300,
        ),
        Task("blaze_hunt", "Collect 6 blaze rods.", _got("blaze_rod", 6), _until("blaze_rods"), _minutes(90), 400),
        Task(
            "pearl_hunt",
            "Collect 12 ender pearls.",
            _got("ender_pearl", 12),
            _named("logs", "planks", "sticks", "wooden_pickaxe", "cobblestone", "stone_pickaxe", "ender_pearls"),
            _minutes(90),
            400,
        ),
        Task(
            "find_the_end",
            "Find the stronghold and enter the End.",
            _entered("end"),
            _until("end"),
            _minutes(150),
            800,
        ),
        Task("beat_the_game", "Kill the Ender Dragon.", _DRAGON_DEAD, _TREE, _minutes(240), 1000),
        # Drills: smelting and iron_age from the stone age on, with the goal text of the task they practice.
        Task(
            "smelting_drill",
            "Smelt 3 iron ingots.",
            _got("iron_ingot", 3),
            _named("raw_iron", "iron_ingots"),
            _minutes(10),
            80,
            kit={"stone_pickaxe": 1, "furnace": 1, "coal": 4},
        ),
        Task(
            "iron_drill",
            "Craft an iron pickaxe.",
            _got("iron_pickaxe"),
            _named("raw_iron", "iron_ingots", "iron_pickaxe"),
            _minutes(15),
            100,
            kit={"stone_pickaxe": 1, "furnace": 1, "crafting_table": 1, "coal": 4, "stick": 2},
        ),
        Task(
            "portal_frame_drill",
            "Build a 4x5 nether portal frame out of obsidian, light it with flint and steel, and enter the Nether.",
            _entered("nether"),
            (
                Milestone("portal_obsidian_2", {"stat": {"world:obsidian_blocks": 2}}, 0.5),
                Milestone("portal_obsidian_6", {"stat": {"world:obsidian_blocks": 6}}, 1.0),
                Milestone("portal_obsidian_10", {"stat": {"world:obsidian_blocks": 10}}, 1.5),
                Milestone("portal_lit", {"stat": {"world:nether_portal": 1}}, 2.0),
                Milestone("nether", _entered("nether"), 3.0),
            ),
            _minutes(10),
            60,
            kit={"obsidian": 12, "cobblestone": 16, "flint_and_steel": 1},
        ),
        Task(
            "obsidian_cast_drill",
            "Find lava, cast obsidian with your water bucket to build a nether portal frame, light it, and enter the Nether.",
            _entered("nether"),
            (
                Milestone("portal_obsidian_2", {"stat": {"world:obsidian_blocks": 2}}, 0.5),
                Milestone("portal_obsidian_6", {"stat": {"world:obsidian_blocks": 6}}, 1.0),
                Milestone("portal_obsidian_10", {"stat": {"world:obsidian_blocks": 10}}, 1.5),
                Milestone("portal_lit", {"stat": {"world:nether_portal": 1}}, 2.0),
                Milestone("nether", _entered("nether"), 3.0),
            ),
            _minutes(15),
            80,
            kit={"iron_pickaxe": 1, "water_bucket": 1, "bucket": 1, "cobblestone": 32, "flint_and_steel": 1},
        ),
    )
}


def get_task(task_id: str) -> Task:
    """Return the task with this id. Raises KeyError naming the known ids on a miss."""
    if task_id not in TASKS:
        raise KeyError(f"unknown task {task_id!r}; known: {', '.join(sorted(TASKS))}")
    return TASKS[task_id]
