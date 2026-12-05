"""Episode score: the share of a task's milestone weight reached, plus the counts the reward shapes with."""

from mcgame.checks import is_satisfied
from mcgame.observation import Observation
from mcgame.tasks import Task


class EpisodeScore:
    def __init__(self, task: Task):
        self.task = task
        self.reached: list[str] = []
        self.invalid_actions = 0
        self.deaths = 0
        self.root_reached = False

    def update(self, observation: Observation) -> list[str]:
        """Record milestones that hold in `observation`; return the names newly reached."""
        new = [
            m.name for m in self.task.milestones if m.name not in self.reached and is_satisfied(m.check, observation)
        ]
        self.reached.extend(new)
        self.deaths = observation.stats.get("deaths", 0)
        self.root_reached = self.root_reached or is_satisfied(self.task.check, observation)
        return new

    @property
    def objective(self) -> float:
        """Reached milestone weight over total weight, in [0, 1]; 1 once the root goal holds."""
        if self.root_reached:
            return 1.0
        total = sum(m.weight for m in self.task.milestones)
        return sum(m.weight for m in self.task.milestones if m.name in self.reached) / total

    def to_dict(self, false_claims: int) -> dict:
        return {
            "task": self.task.id,
            "objective": self.objective,
            "root_reached": self.root_reached,
            "milestones_reached": list(self.reached),
            "false_claims": false_claims,
            "invalid_actions": self.invalid_actions,
            "deaths": self.deaths,
        }
