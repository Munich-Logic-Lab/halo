"""The actions the model can call: world actions a backend executes and goal actions the service handles.

Each action is one tool call. `TOOL_SCHEMAS` holds them as OpenAI-style function definitions, which is the
format vLLM, OpenRouter and Halo's native tool-use environments read.
"""

from dataclasses import dataclass

from mcgame.vocab import DIRECTIONS, EQUIP_SLOTS, normalize_name

_INT = {"type": "integer"}
_NAME = {"type": "string"}
_COUNT = {"type": "integer", "minimum": 1, "default": 1}
_XYZ = {"x": _INT, "y": _INT, "z": _INT}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


WORLD_TOOL_SCHEMAS = [
    _tool(
        "goto",
        "Walk to coordinates (x, y, z) or to the nearest block or entity named by target.",
        {**_XYZ, "target": _NAME},
        [],
    ),
    _tool(
        "explore",
        "Walk about `distance` blocks in a direction, or a direction of the backend's choice, to find new terrain.",
        {
            "direction": {"type": "string", "enum": list(DIRECTIONS)},
            "distance": {"type": "integer", "minimum": 8, "default": 64},
        },
        [],
    ),
    _tool(
        "mine",
        "Find, walk to and break `count` blocks of a type, collecting the drops.",
        {"block": _NAME, "count": _COUNT},
        ["block"],
    ),
    _tool(
        "craft",
        "Craft `count` of an item, using or placing a crafting table when the recipe needs one.",
        {"item": _NAME, "count": _COUNT},
        ["item"],
    ),
    _tool(
        "smelt",
        "Smelt until `count` of the named output item is made, using or placing a furnace. Fuel is "
        "picked from the inventory unless named.",
        {"item": _NAME, "count": _COUNT, "fuel": _NAME},
        ["item"],
    ),
    _tool(
        "place",
        "Place a block at (x, y, z), or next to the player when no position is given.",
        {"block": _NAME, **_XYZ},
        ["block"],
    ),
    _tool(
        "use",
        "Use an item: on a block at (x, y, z), on the nearest block or entity named by target, or in the air "
        "(flint_and_steel on a portal frame, ender_eye, bucket, bed).",
        {"item": _NAME, **_XYZ, "target": _NAME},
        ["item"],
    ),
    _tool(
        "equip",
        "Move an item to a slot: hand, offhand, head, chest, legs or feet.",
        {"item": _NAME, "slot": {"type": "string", "enum": list(EQUIP_SLOTS), "default": "hand"}},
        ["item"],
    ),
    _tool(
        "attack",
        "Fight the nearest entities of a type until `count` are killed or the fight is lost.",
        {"target": _NAME, "count": _COUNT},
        ["target"],
    ),
    _tool("eat", "Eat a food item, or the best food in the inventory when none is named.", {"item": _NAME}, []),
    _tool(
        "wait",
        "Stand still for a number of seconds, for example to let night pass in a shelter.",
        {"seconds": {"type": "integer", "minimum": 1, "maximum": 600}},
        ["seconds"],
    ),
    _tool(
        "scan",
        "Inspect the block you are looking at and list exact (x, y, z) coordinates of nearby blocks "
        "(optionally filtered by block name).",
        {
            "radius": {"type": "integer", "minimum": 1, "maximum": 6, "default": 3},
            "block": _NAME,
        },
        [],
    ),
]

_GOAL_SPEC = {
    "type": "object",
    "properties": {
        "text": _NAME,
        "check": {"type": "object", "description": "Optional check; see the system prompt."},
    },
    "required": ["text"],
}

GOAL_TOOL_SCHEMAS = [
    _tool(
        "plan",
        "Add subgoals under a goal in your goal tree, in the order you mean to do them.",
        {"parent": _NAME, "subgoals": {"type": "array", "items": _GOAL_SPEC, "minItems": 1}},
        ["parent", "subgoals"],
    ),
    _tool(
        "done",
        "Mark a goal as finished. A goal with a check only counts once the game state confirms it.",
        {"goal": _NAME},
        ["goal"],
    ),
    _tool(
        "drop",
        "Abandon a goal, with the reason, so you can plan another way.",
        {"goal": _NAME, "reason": _NAME},
        ["goal", "reason"],
    ),
]

TOOL_SCHEMAS = WORLD_TOOL_SCHEMAS + GOAL_TOOL_SCHEMAS

WORLD_ACTIONS = frozenset(schema["function"]["name"] for schema in WORLD_TOOL_SCHEMAS)
GOAL_ACTIONS = frozenset(schema["function"]["name"] for schema in GOAL_TOOL_SCHEMAS)

_SCHEMA_BY_NAME = {schema["function"]["name"]: schema["function"]["parameters"] for schema in TOOL_SCHEMAS}
_NAME_ARGS = frozenset({"target", "block", "item", "fuel"})


class ActionError(ValueError):
    """A tool call the contract does not accept; its message is shown to the model."""


@dataclass(frozen=True)
class Action:
    name: str
    args: dict

    @property
    def is_world_action(self) -> bool:
        return self.name in WORLD_ACTIONS


def _validate_arg(action: str, key: str, value: object, spec: dict) -> object:
    kind = spec.get("type")
    if kind == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ActionError(f"{action}: '{key}' must be an integer, got {value!r}")
        if "minimum" in spec and value < spec["minimum"]:
            raise ActionError(f"{action}: '{key}' must be at least {spec['minimum']}, got {value}")
        if "maximum" in spec and value > spec["maximum"]:
            raise ActionError(f"{action}: '{key}' must be at most {spec['maximum']}, got {value}")
        return value
    if kind == "string":
        if not isinstance(value, str) or not value.strip():
            raise ActionError(f"{action}: '{key}' must be a non-empty string, got {value!r}")
        if "enum" in spec and value not in spec["enum"]:
            raise ActionError(f"{action}: '{key}' must be one of {spec['enum']}, got {value!r}")
        return normalize_name(value) if key in _NAME_ARGS else value.strip()
    if kind == "array":
        if not isinstance(value, list) or len(value) < spec.get("minItems", 0):
            raise ActionError(f"{action}: '{key}' must be a list with at least {spec.get('minItems', 0)} items")
        return value
    if kind == "object":
        if not isinstance(value, dict):
            raise ActionError(f"{action}: '{key}' must be an object, got {value!r}")
        return value
    raise AssertionError(f"schema of {action} has an unhandled type {kind!r}")


def parse_action(name: str, args: dict | None) -> Action:
    """Validate a tool call against `TOOL_SCHEMAS` and return it with defaults filled and names normalized.

    Raises ActionError, whose message is meant for the model, on an unknown tool or a bad argument.
    """
    if name not in _SCHEMA_BY_NAME:
        raise ActionError(f"unknown tool {name!r}; available: {', '.join(sorted(_SCHEMA_BY_NAME))}")
    if args is not None and not isinstance(args, dict):
        raise ActionError(f"{name}: arguments must be an object, got {args!r}")
    schema = _SCHEMA_BY_NAME[name]
    properties = schema["properties"]
    args = dict(args or {})
    unknown = set(args) - set(properties)
    if unknown:
        raise ActionError(f"{name}: unknown arguments {sorted(unknown)}; allowed: {sorted(properties)}")
    for key in schema["required"]:
        if key not in args:
            raise ActionError(f"{name}: missing required argument '{key}'")
    parsed = {key: _validate_arg(name, key, value, properties[key]) for key, value in args.items()}
    for key, spec in properties.items():
        if key not in parsed and "default" in spec:
            parsed[key] = spec["default"]
    coords = [key for key in ("x", "y", "z") if key in parsed]
    if coords and len(coords) != 3:
        raise ActionError(f"{name}: give all of x, y and z, or none of them")
    if name == "goto" and bool(coords) == ("target" in parsed):
        raise ActionError("goto: give either x, y and z, or target, not both or neither")
    return Action(name=name, args=parsed)
