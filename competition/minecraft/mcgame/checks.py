"""Checks: small JSON predicates over an observation that decide whether a goal is reached.

A check is a dict with exactly one key:

    {"has": {"iron_ingot": 3}}             inventory holds at least these counts
    {"dimension": "nether"}                the player is in this dimension
    {"stat": {"killed:blaze": 6}}          a backend counter is at least this value
    {"all": [<check>, ...]}                every sub-check holds
    {"any": [<check>, ...]}                at least one sub-check holds
"""

from mcgame.observation import Observation
from mcgame.vocab import DIMENSIONS, normalize_name

Check = dict


def _validate_counts(kind: str, value: object) -> dict[str, int]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"check '{kind}' takes a non-empty object of name to count, got {value!r}")
    counts = {}
    for name, count in value.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"check '{kind}' needs a count >= 1 for {name!r}, got {count!r}")
        counts[name if kind == "stat" else normalize_name(name)] = count
    return counts


def validate_check(check: object) -> Check:
    """Raise ValueError if `check` is malformed; return it with item names normalized."""
    if not isinstance(check, dict) or len(check) != 1:
        raise ValueError(f"a check is an object with exactly one key, got {check!r}")
    ((kind, value),) = check.items()
    if kind in ("has", "stat"):
        return {kind: _validate_counts(kind, value)}
    if kind == "dimension":
        if value not in DIMENSIONS:
            raise ValueError(f"check 'dimension' takes one of {DIMENSIONS}, got {value!r}")
        return {kind: value}
    if kind in ("all", "any"):
        if not isinstance(value, list) or not value:
            raise ValueError(f"check '{kind}' takes a non-empty list of checks, got {value!r}")
        return {kind: [validate_check(sub) for sub in value]}
    raise ValueError(f"unknown check kind {kind!r}; use has, dimension, stat, all or any")


def is_satisfied(check: Check, observation: Observation) -> bool:
    """Return whether a validated check holds in `observation`."""
    ((kind, value),) = check.items()
    if kind == "has":
        return all(observation.inventory.get(name, 0) >= count for name, count in value.items())
    if kind == "dimension":
        return observation.dimension == value
    if kind == "stat":
        return all(observation.stats.get(name, 0) >= count for name, count in value.items())
    if kind == "all":
        return all(is_satisfied(sub, observation) for sub in value)
    return any(is_satisfied(sub, observation) for sub in value)


def describe_check(check: Check) -> str:
    """Return a short human-readable form of a check, for the observation text."""
    ((kind, value),) = check.items()
    if kind in ("has", "stat"):
        return f"{kind} " + ", ".join(f"{name}>={count}" for name, count in value.items())
    if kind == "dimension":
        return f"in {value}"
    joiner = " and " if kind == "all" else " or "
    return "(" + joiner.join(describe_check(sub) for sub in value) + ")"
