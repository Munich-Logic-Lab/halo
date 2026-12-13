"""A small deterministic stand-in for the game, for tests and for building against the contract.

It is not a simulator to train on: recipes are trimmed, there is no terrain and every outcome is fixed.
It does keep every rule of the contract (stats, starts from nothing, failures with reasons), so code that works against it
works against a real backend.
"""

import random
import threading
from collections import Counter
from dataclasses import dataclass, field

from mcgame.actions import Action
from mcgame.backend import BackendBase, EpisodeStart
from mcgame.observation import ActionResult, Entity, Observation

_PICKAXE_TIER = {"wooden_pickaxe": 1, "stone_pickaxe": 2, "iron_pickaxe": 3, "diamond_pickaxe": 4}

# block -> (drop, pickaxe tier needed)
_BLOCKS = {
    "oak_log": ("oak_log", 0),
    "stone": ("cobblestone", 1),
    "coal_ore": ("coal", 1),
    "iron_ore": ("raw_iron", 2),
    "diamond_ore": ("diamond", 3),
    "obsidian": ("obsidian", 4),
    "gravel": ("flint", 0),
    "netherrack": ("netherrack", 1),
}

_BLOCKS_BY_DIMENSION = {
    "overworld": ("oak_log", "stone", "coal_ore", "iron_ore", "diamond_ore", "obsidian", "gravel"),
    "nether": ("netherrack",),
    "end": (),
}

# entity -> (dimension, drop, health lost per kill)
_ENTITIES = {
    "zombie": ("overworld", "rotten_flesh", 2),
    "enderman": ("overworld", "ender_pearl", 3),
    "blaze": ("nether", "blaze_rod", 3),
    "ender_dragon": ("end", None, 8),
}

# output -> (yield per craft, ingredients per craft)
_RECIPES = {
    "oak_planks": (4, {"oak_log": 1}),
    "stick": (4, {"oak_planks": 2}),
    "crafting_table": (1, {"oak_planks": 4}),
    "wooden_pickaxe": (1, {"oak_planks": 3, "stick": 2}),
    "stone_pickaxe": (1, {"cobblestone": 3, "stick": 2}),
    "iron_pickaxe": (1, {"iron_ingot": 3, "stick": 2}),
    "diamond_pickaxe": (1, {"diamond": 3, "stick": 2}),
    "iron_sword": (1, {"iron_ingot": 2, "stick": 1}),
    "diamond_sword": (1, {"diamond": 2, "stick": 1}),
    "furnace": (1, {"cobblestone": 8}),
    "flint_and_steel": (1, {"iron_ingot": 1, "flint": 1}),
    "bucket": (1, {"iron_ingot": 3}),
    "blaze_powder": (2, {"blaze_rod": 1}),
    "ender_eye": (1, {"ender_pearl": 1, "blaze_powder": 1}),
}
_SMELTING = {"iron_ingot": "raw_iron"}
_FUELS = ("coal", "oak_planks", "oak_log")
_STATIONS = ("crafting_table", "furnace")
# Game seconds an action takes, a rough match for the real game: walking about 4.3 blocks a second, a block a
# few seconds to reach and break, a furnace 10 s an item.
ACTION_SECONDS = {
    "goto": lambda args: 20.0,
    "explore": lambda args: args.get("distance", 64) / 4.3,
    "mine": lambda args: 6.0 * args.get("count", 1),
    "craft": lambda args: 2.0,
    "smelt": lambda args: 10.0 * args.get("count", 1),
    "place": lambda args: 1.0,
    "use": lambda args: 2.0,
    "equip": lambda args: 0.5,
    "attack": lambda args: 8.0 * args.get("count", 1),
    "eat": lambda args: 2.0,
    "wait": lambda args: float(args["seconds"]),
    "scan": lambda args: 0.5,
}
_FOODS = {"bread": 5, "cooked_beef": 8, "rotten_flesh": 2}
_SWORDS = ("diamond_sword", "iron_sword")


@dataclass
class _World:
    position: list[int]
    dimension: str
    inventory: Counter = field(default_factory=Counter)
    stats: Counter = field(default_factory=Counter)
    armor: dict[str, str] = field(default_factory=dict)
    held: str | None = None
    health: float = 20.0
    food: int = 20
    actions: int = 0
    game_time: float = 0.0
    night: bool = False
    stations: set[str] = field(default_factory=set)  # crafting_table / furnace placed within reach

    def give(self, item: str, count: int) -> None:
        self.inventory[item] += count
        self.stats[f"obtained:{item}"] += count

    def take(self, items: dict[str, int]) -> None:
        for item, count in items.items():
            self.inventory[item] -= count
            if self.inventory[item] <= 0:
                del self.inventory[item]

    def enter(self, dimension: str) -> None:
        self.dimension = dimension
        self.stations.clear()
        self.stats[f"entered:{dimension}"] = 1


class FakeBackend(BackendBase):
    name = "fake"

    def __init__(self):
        self._worlds: dict[str, _World] = {}
        self._lock = threading.Lock()

    def reset(self, episodes: list[EpisodeStart]) -> list[Observation]:
        observations = []
        for start in episodes:
            rng = random.Random(start.seed)
            world = _World(position=[rng.randint(-200, 200), 64, rng.randint(-200, 200)], dimension="overworld")
            world.enter("overworld")
            world.inventory.update(start.task.kit)  # a kit is held, not obtained
            with self._lock:
                self._worlds[start.episode_id] = world
            observations.append(self._observe(world, ActionResult(True, f"started task {start.task.id}")))
        return observations

    def step(self, moves: list[tuple[str, Action]]) -> list[Observation]:
        observations = []
        for episode_id, action in moves:
            with self._lock:
                world = self._worlds[episode_id]
            result = getattr(self, f"_do_{action.name}")(world, **action.args)
            world.game_time += ACTION_SECONDS[action.name](action.args)
            self._tick(world)
            observations.append(self._observe(world, result))
        return observations

    def close(self, episode_ids: list[str]) -> None:
        with self._lock:
            for episode_id in episode_ids:
                self._worlds.pop(episode_id, None)

    def _do_goto(self, world: _World, x=None, y=None, z=None, target=None) -> ActionResult:
        if target is None:
            world.position = [x, y, z]
            return ActionResult(True, f"arrived at {x} {y} {z}")
        if target not in _BLOCKS_BY_DIMENSION[world.dimension] and _ENTITIES.get(target, ("",))[0] != world.dimension:
            return ActionResult(False, f"no {target} known nearby in the {world.dimension}; explore first")
        world.position[0] += 8
        return ActionResult(True, f"arrived next to {target}")

    def _do_explore(self, world: _World, direction=None, distance=64) -> ActionResult:
        dx, dz = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}.get(direction, (1, 0))
        world.position[0] += dx * distance
        world.position[2] += dz * distance
        world.stations.clear()  # placed stations stay behind
        return ActionResult(True, f"walked {distance} blocks {direction or 'east'}")

    def _do_mine(self, world: _World, block, count=1) -> ActionResult:
        if block not in _BLOCKS_BY_DIMENSION[world.dimension]:
            return ActionResult(False, f"no {block} within reach in the {world.dimension}")
        drop, tier = _BLOCKS[block]
        best = max((_PICKAXE_TIER.get(item, 0) for item in world.inventory), default=0)
        if best < tier:
            tools = [pickaxe for pickaxe, level in _PICKAXE_TIER.items() if level >= tier]
            return ActionResult(False, f"{block} needs one of {', '.join(tools)}")
        world.give(drop, count)
        world.stats[f"mined:{block}"] += count
        return ActionResult(True, f"mined {count} {block}, got {count} {drop}")

    def _do_craft(self, world: _World, item, count=1) -> ActionResult:
        if item not in _RECIPES:
            return ActionResult(False, f"no recipe for {item}")
        per_craft, ingredients = _RECIPES[item]
        crafts = -(-count // per_craft)
        needed = {name: amount * crafts for name, amount in ingredients.items()}
        missing = {
            name: amount - world.inventory[name] for name, amount in needed.items() if world.inventory[name] < amount
        }
        if missing:
            return ActionResult(False, "missing " + ", ".join(f"{n} {a}" for n, a in missing.items()))
        world.take(needed)
        world.give(item, crafts * per_craft)
        return ActionResult(True, f"crafted {crafts * per_craft} {item}")

    def _do_smelt(self, world: _World, item, count=1, fuel=None) -> ActionResult:
        source = _SMELTING.get(item)
        if source is None:
            return ActionResult(False, f"{item} is not a smelting output")
        if world.inventory["furnace"] < 1 and "furnace" not in world.stations:
            return ActionResult(False, "no furnace in the inventory or within reach; craft one from 8 cobblestone")
        fuel = fuel or next((f for f in _FUELS if world.inventory[f] > 0), None)
        if fuel is None or world.inventory[fuel] < 1:
            return ActionResult(False, "no fuel")
        if world.inventory[source] < count:
            return ActionResult(False, f"need {count} {source}, have {world.inventory[source]}")
        world.take({source: count, fuel: 1})
        world.give(item, count)
        return ActionResult(True, f"smelted {count} {item}")

    def _do_place(self, world: _World, block, x=None, y=None, z=None) -> ActionResult:
        if world.inventory[block] < 1:
            return ActionResult(False, f"no {block} in the inventory")
        world.take({block: 1})
        if block in _STATIONS:
            world.stations.add(block)
        if block == "obsidian":
            world.stats["world:obsidian_blocks"] += 1
        return ActionResult(True, f"placed {block}")

    def _do_use(self, world: _World, item, x=None, y=None, z=None, target=None) -> ActionResult:
        if world.inventory[item] < 1:
            return ActionResult(False, f"no {item} in the inventory")
        if item == "flint_and_steel" and world.dimension == "overworld":
            if world.inventory["obsidian"] + world.stats["world:obsidian_blocks"] < 10:
                return ActionResult(False, "a portal frame needs 10 obsidian")
            need = max(0, 10 - world.stats["world:obsidian_blocks"])
            if need:
                world.take({"obsidian": need})
            world.stats["world:nether_portal"] = 1
            world.enter("nether")
            return ActionResult(True, "lit a nether portal and went through")
        if item == "flint_and_steel" and world.dimension == "nether":
            world.enter("overworld")
            return ActionResult(True, "relit the portal and went back to the overworld")
        if item == "ender_eye" and world.dimension == "overworld":
            if world.inventory["ender_eye"] < 12:
                return ActionResult(False, "the end portal needs 12 eyes of ender")
            world.take({"ender_eye": 12})
            world.enter("end")
            return ActionResult(True, "found the stronghold, filled the end portal and went through")
        return ActionResult(False, f"using {item} here does nothing")

    def _do_equip(self, world: _World, item, slot="hand") -> ActionResult:
        if world.inventory[item] < 1:
            return ActionResult(False, f"no {item} in the inventory")
        if slot == "hand":
            world.held = item
        else:
            world.armor[slot] = item
        return ActionResult(True, f"equipped {item} in {slot}")

    def _do_attack(self, world: _World, target, count=1) -> ActionResult:
        if target not in _ENTITIES or _ENTITIES[target][0] != world.dimension:
            return ActionResult(False, f"no {target} nearby in the {world.dimension}")
        _, drop, damage = _ENTITIES[target]
        armed = any(world.inventory[sword] > 0 for sword in _SWORDS)
        cost = damage * count * (1 if armed else 3) / (2 if len(world.armor) == 4 else 1)
        if cost >= world.health:
            self._die(world)
            return ActionResult(False, f"killed by {target}; respawned in the overworld with an empty inventory")
        world.health -= cost
        world.stats[f"killed:{target}"] += count
        if drop:
            world.give(drop, count)
        return ActionResult(True, f"killed {count} {target}")

    def _do_eat(self, world: _World, item=None) -> ActionResult:
        item = item or next((food for food in _FOODS if world.inventory[food] > 0), None)
        if item is None or world.inventory[item] < 1 or item not in _FOODS:
            return ActionResult(False, "no food to eat")
        world.take({item: 1})
        world.food = min(20, world.food + _FOODS[item])
        world.health = min(20.0, world.health + 4)
        return ActionResult(True, f"ate {item}")

    def _do_wait(self, world: _World, seconds) -> ActionResult:
        if seconds >= 300:
            world.night = not world.night
        world.health = min(20.0, world.health + seconds / 30)
        return ActionResult(True, f"waited {seconds} seconds")

    def _do_scan(self, world: _World, radius: int = 3, block: str | None = None) -> ActionResult:
        x, y, z = world.position
        available = list(_BLOCKS_BY_DIMENSION[world.dimension]) + sorted(world.stations)
        if block:
            available = [name for name in available if name == block]
        listed = [f"{name}({x + i + 1} {y} {z})" for i, name in enumerate(available[:10])]
        looking = f"{available[0]} at {x + 1} {y} {z}" if available else "none"
        return ActionResult(True, f"looking at: {looking}; blocks(r={radius}): {', '.join(listed) or 'none'}")

    @staticmethod
    def _tick(world: _World) -> None:
        world.actions += 1
        if world.actions % 4 == 0:
            world.food = max(0, world.food - 1)
        if world.food == 0:
            world.health -= 1
            if world.health <= 0:
                FakeBackend._die(world)

    @staticmethod
    def _die(world: _World) -> None:
        world.stats["deaths"] += 1
        world.inventory.clear()
        world.armor.clear()
        world.held, world.health, world.food = None, 20.0, 20
        world.enter("overworld")

    @staticmethod
    def _observe(world: _World, result: ActionResult) -> Observation:
        blocks = {block: 4.0 + 3 * i for i, block in enumerate(_BLOCKS_BY_DIMENSION[world.dimension])}
        blocks.update({station: 1.0 for station in world.stations})
        x, y, z = world.position
        positions = {name: (x + int(dist), y, z) for name, dist in blocks.items()}
        entities = [Entity(name, 12.0, hostile=True) for name, spec in _ENTITIES.items() if spec[0] == world.dimension]
        return Observation(
            result=result,
            position=tuple(world.position),
            dimension=world.dimension,
            time_of_day="night" if world.night else "day",
            health=world.health,
            food=world.food,
            air=20,
            game_time=world.game_time,
            held=world.held,
            armor=dict(world.armor),
            inventory=dict(world.inventory),
            nearby_blocks=blocks,
            nearby_block_positions=positions,
            nearby_entities=entities,
            stats=dict(world.stats),
            craftable=[
                item
                for item, (_, ingredients) in _RECIPES.items()
                if all(world.inventory[name] >= amount for name, amount in ingredients.items())
            ],
        )
