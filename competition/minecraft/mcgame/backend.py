"""The interface every game backend implements, and the registry the service picks a backend from."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from mcgame.actions import Action
from mcgame.observation import Observation
from mcgame.tasks import Task


@dataclass(frozen=True)
class EpisodeStart:
    episode_id: str
    task: Task
    seed: int


class BackendBase(ABC):
    """A game backend. Calls are batched; the service may call from several threads at once, always for
    disjoint episode ids, so a backend guards only state it shares between episodes.

    A backend never raises for something the model did wrong: it returns an Observation whose `result.ok` is
    False with the reason. It raises only for its own faults (a crashed server, a lost connection).
    """

    name: str

    @abstractmethod
    def reset(self, episodes: list[EpisodeStart]) -> list[Observation]:
        """Start each episode from its task's dimension, kit and armor; return the first observations in order.

        The same task and seed must give the same start wherever the backend can make it so.
        """

    @abstractmethod
    def step(self, moves: list[tuple[str, Action]]) -> list[Observation]:
        """Run one world action per episode to completion or failure; return the observations in order."""

    @abstractmethod
    def close(self, episode_ids: list[str]) -> None:
        """Free the episodes' resources. Closing an unknown id is not an error."""


_backends: dict[str, Callable[..., BackendBase]] = {}


def register_backend(name: str, factory: Callable[..., BackendBase]) -> None:
    if name in _backends:
        raise ValueError(f"backend {name!r} is already registered")
    _backends[name] = factory


def build_backend(name: str, **options) -> BackendBase:
    """Build a registered backend. Raises KeyError naming the registered backends on a miss."""
    if name not in _backends:
        raise KeyError(f"unknown backend {name!r}; registered: {', '.join(sorted(_backends))}")
    return _backends[name](**options)
