"""How an episode's history is shortened for the model: older game replies keep only their first line.

The agent loop and the Halo environment both read it, so the model sees the same history in training and in eval.
"""

from collections.abc import Sequence

OMITTED_SUFFIX = " [older state omitted]"


def shortened_reply(content: str) -> str:
    """The reply's first line, the `last action:` result, marked as cut."""
    return (content.splitlines()[0] if content else "") + OMITTED_SUFFIX


def replies_to_shorten(roles: Sequence[str], keep_last: int) -> set[int]:
    """Indices of the tool replies to shorten: all but the last `keep_last`; none when `keep_last` is 0 or less."""
    if keep_last <= 0:
        return set()
    return set([index for index, role in enumerate(roles) if role == "tool"][:-keep_last])
