"""The observation every backend returns after reset and after each world action, and its text rendering."""

from dataclasses import asdict, dataclass, field

# Caps that keep one rendered observation near 400 tokens.
MAX_NEARBY_BLOCKS = 12
MAX_NEARBY_ENTITIES = 8
MAX_INVENTORY_ENTRIES = 36


@dataclass
class ActionResult:
    """What happened to the last action: `ok` and a one-line reason the model can act on."""

    ok: bool
    message: str


@dataclass
class Entity:
    name: str
    distance: float
    hostile: bool = False


@dataclass
class Observation:
    """Game state after an action. Every field is filled by every backend; `biome` may be None.

    `nearby_blocks` maps a block name to the distance of its nearest instance within the backend's scan radius.
    `stats` holds monotone counters such as `killed:blaze`, `deaths` or `entered:nether`.
    """

    result: ActionResult
    position: tuple[int, int, int]
    dimension: str
    time_of_day: str  # "day" or "night"
    health: float  # 0..20
    food: int  # 0..20
    held: str | None
    armor: dict[str, str] = field(default_factory=dict)  # slot -> item
    inventory: dict[str, int] = field(default_factory=dict)
    nearby_blocks: dict[str, float] = field(default_factory=dict)
    nearby_entities: list[Entity] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    biome: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Observation":
        data = dict(data)
        data["result"] = ActionResult(**data["result"])
        data["position"] = tuple(data["position"])
        data["nearby_entities"] = [Entity(**entity) for entity in data.get("nearby_entities", [])]
        return cls(**data)


def render_observation(observation: Observation) -> str:
    """Render the observation as the compact, fixed-order text block the model reads."""
    x, y, z = observation.position
    status = "ok" if observation.result.ok else "failed"
    lines = [
        f"last action: {status}: {observation.result.message}",
        f"at {x} {y} {z} in {observation.dimension}"
        + (f" ({observation.biome})" if observation.biome else "")
        + f", {observation.time_of_day}",
        f"health {observation.health:g}/20, food {observation.food}/20, holding {observation.held or 'nothing'}",
    ]
    if observation.armor:
        lines.append("armor: " + ", ".join(f"{slot} {item}" for slot, item in sorted(observation.armor.items())))
    inventory = sorted(observation.inventory.items())[:MAX_INVENTORY_ENTRIES]
    lines.append("inventory: " + (", ".join(f"{name} {count}" for name, count in inventory) or "empty"))
    blocks = sorted(observation.nearby_blocks.items(), key=lambda item: item[1])[:MAX_NEARBY_BLOCKS]
    lines.append("nearby blocks: " + (", ".join(f"{name} {dist:.0f}m" for name, dist in blocks) or "none"))
    entities = sorted(observation.nearby_entities, key=lambda entity: entity.distance)[:MAX_NEARBY_ENTITIES]
    lines.append(
        "nearby entities: "
        + (", ".join(f"{e.name}{' (hostile)' if e.hostile else ''} {e.distance:.0f}m" for e in entities) or "none")
    )
    return "\n".join(lines)
