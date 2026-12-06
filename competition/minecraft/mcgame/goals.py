"""The model's goal tree: a root goal the task sets and subgoals the model plans, changes and closes during play.

Goal ids are paths: the root is `g`, its children `g.1`, `g.2`, their children `g.1.1`, and so on, so an id
says where a goal sits. A goal with a check closes only when the game state confirms it, either automatically
after any action or when the model calls `done`. A `done` on a goal whose check does not hold is a false claim:
the goal stays open and the claim is counted.
"""

from dataclasses import dataclass, field

from mcgame.checks import Check, describe_check, is_satisfied, validate_check
from mcgame.observation import Observation

OPEN, DONE, DROPPED = "open", "done", "dropped"

# Caps on what the model can build, so a runaway plan cannot flood the observation.
MAX_GOALS = 64
MAX_DEPTH = 6
MAX_GOAL_TEXT = 120


@dataclass
class Goal:
    id: str
    text: str
    check: Check | None = None
    status: str = OPEN
    verified: bool = False  # closed by its check, not only by the model's word
    note: str = ""
    children: list["Goal"] = field(default_factory=list)


class GoalError(ValueError):
    """A goal action the tree refuses; its message is shown to the model."""


class GoalTree:
    def __init__(self, root_text: str, root_check: Check | None):
        self.root = Goal(id="g", text=root_text, check=validate_check(root_check) if root_check else None)
        self._by_id = {"g": self.root}
        self.false_claims = 0

    def plan(self, parent_id: str, subgoals: list[dict]) -> list[str]:
        """Add subgoals under an open goal and return their ids. Raises GoalError on a bad request."""
        parent = self._open_goal(parent_id)
        if parent_id.count(".") + 1 >= MAX_DEPTH:
            raise GoalError(f"plan: the tree is at most {MAX_DEPTH} levels deep; plan under a higher goal")
        if len(self._by_id) + len(subgoals) > MAX_GOALS:
            raise GoalError(f"plan: the tree holds at most {MAX_GOALS} goals; drop finished branches first")
        built = []
        for spec in subgoals:
            if not isinstance(spec, dict) or not isinstance(spec.get("text"), str) or not spec["text"].strip():
                raise GoalError(f"plan: each subgoal needs a non-empty 'text', got {spec!r}")
            try:
                check = validate_check(spec["check"]) if spec.get("check") is not None else None
            except ValueError as error:
                raise GoalError(f"plan: {error}") from error
            built.append((spec["text"].strip()[:MAX_GOAL_TEXT], check))
        open_siblings = {
            (child.text.lower(), str(child.check)): child.id for child in parent.children if child.status == OPEN
        }
        for text, check in built:
            twin = open_siblings.get((text.lower(), str(check)))
            if twin is not None:
                raise GoalError(f"plan: {twin} already holds '{text}' under {parent.id}; work on it or drop it first")
        ids = []
        for text, check in built:
            goal = Goal(id=f"{parent.id}.{len(parent.children) + 1}", text=text, check=check)
            parent.children.append(goal)
            self._by_id[goal.id] = goal
            ids.append(goal.id)
        return ids

    def claim_done(self, goal_id: str, observation: Observation) -> str:
        """Handle the model's `done`. Returns the message for the model; counts a false claim on a failed check."""
        goal = self._open_goal(goal_id)
        if goal.check is None:
            goal.status = DONE
            return f"{goal.id} marked done (it has no check, so the game cannot confirm it)"
        if is_satisfied(goal.check, observation):
            self._close_verified(goal)
            return f"{goal.id} done, confirmed by the game"
        self.false_claims += 1
        return f"{goal.id} is not done: the game does not show {describe_check(goal.check)}"

    def drop(self, goal_id: str, reason: str) -> str:
        goal = self._open_goal(goal_id)
        if goal is self.root:
            raise GoalError("drop: the root goal is the task and cannot be dropped")
        goal.status, goal.note = DROPPED, reason.strip()[:MAX_GOAL_TEXT]
        return f"{goal.id} dropped"

    def update(self, observation: Observation) -> list[str]:
        """Close every open goal whose check holds; return the ids closed, deepest first."""
        closed = []
        for goal in reversed(list(self._by_id.values())):
            if goal.status == OPEN and goal.check is not None and is_satisfied(goal.check, observation):
                self._close_verified(goal)
                closed.append(goal.id)
        return closed

    @property
    def root_done(self) -> bool:
        return self.root.status == DONE and self.root.verified

    def render(self) -> str:
        """Render the tree as indented lines; closed branches collapse to one line."""
        lines = []

        def walk(goal: Goal, depth: int) -> None:
            mark = {OPEN: "[ ]", DONE: "[x]", DROPPED: "[-]"}[goal.status]
            check = f" (check: {describe_check(goal.check)})" if goal.check else ""
            lines.append(f"{'  ' * depth}{mark} {goal.id}: {goal.text}{check}")
            if goal.status == OPEN:
                for child in goal.children:
                    walk(child, depth + 1)

        walk(self.root, 0)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        def encode(goal: Goal) -> dict:
            return {
                "id": goal.id,
                "text": goal.text,
                "check": goal.check,
                "status": goal.status,
                "verified": goal.verified,
                "note": goal.note,
                "children": [encode(c) for c in goal.children],
            }

        return {"root": encode(self.root), "false_claims": self.false_claims}

    def _open_goal(self, goal_id: str) -> Goal:
        # A model often copies the rendered line ("g.1: get iron"); its first token is the id.
        goal = self._by_id.get(goal_id) or self._by_id.get(goal_id.split()[0].rstrip(":") if goal_id.split() else "")
        if goal is None:
            raise GoalError(f"no goal {goal_id!r}; goal ids look like g, g.1, g.1.2")
        if goal.status != OPEN:
            raise GoalError(f"goal {goal_id} is already {goal.status}")
        return goal

    def _close_verified(self, goal: Goal) -> None:
        goal.status, goal.verified = DONE, True
