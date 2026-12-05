"""Canonical names for items, blocks, entities and dimensions.

Every name that crosses the contract is a Minecraft 1.21 resource id without the `minecraft:` prefix
(`oak_log`, `iron_ingot`, `ender_dragon`). A backend on another game version maps its native names to these.
"""

DIMENSIONS = ("overworld", "nether", "end")

EQUIP_SLOTS = ("hand", "offhand", "head", "chest", "legs", "feet")

DIRECTIONS = ("north", "south", "east", "west")


def normalize_name(name: str) -> str:
    """Return the canonical form of a name: lowercase, no `minecraft:` prefix, spaces as underscores.

    Raises ValueError on an empty name.
    """
    cleaned = name.strip().lower().removeprefix("minecraft:").replace(" ", "_").replace("-", "_")
    if not cleaned:
        raise ValueError("an item, block or entity name must not be empty")
    return cleaned
