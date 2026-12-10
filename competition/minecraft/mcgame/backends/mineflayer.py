"""The Mineflayer backend: real Minecraft Java 1.21 servers, played by bots in the Node sidecar of `mineflayer/`.

This module only translates the backend interface into the sidecar's HTTP API; the sidecar runs the actions,
keeps the stats counters and fills the observation. Episodes of a batch run concurrently, one thread each. `url` may
list several sidecars, comma-separated, each driving its own worlds: one Node process runs every bot it holds on one
thread, so a large fleet is split over several, and each episode stays on the sidecar that started it.
`max_concurrent_starts` staggers episode starts: each start generates fresh terrain around its spawn, and a fleet
that starts dozens at once runs past the bot's 10 s wait for its chunks.
"""

import contextlib
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from mcgame.actions import Action
from mcgame.backend import BackendBase, EpisodeStart
from mcgame.observation import Observation

# Seconds of slack the HTTP call gets beyond the action's own budget, for the reply to arrive.
_HTTP_SLACK_S = 30
_START_TIMEOUT_S = 180  # a bot joins and the start chunks generate
_SECONDS_PER_SMELT = 10  # a furnace makes one item in 10 s


class MineflayerError(RuntimeError):
    """The sidecar failed on its own: it is unreachable, has no free bot slot, or lost a bot or a server."""


class MineflayerBackend(BackendBase):
    name = "mineflayer"

    def __init__(
        self,
        url: str = "http://127.0.0.1:8780",
        action_timeout: float = 120.0,
        max_workers: int = 64,
        max_concurrent_starts: int = 0,
    ):
        """`max_concurrent_starts` 0 starts every episode of every batch at once."""
        self.urls = [part.strip().rstrip("/") for part in url.split(",") if part.strip()]
        self.action_timeout = float(action_timeout)
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mineflayer")
        self._homes: dict[str, str] = {}  # episode id -> the sidecar that holds it
        self._lock = threading.Lock()
        self._starting = threading.BoundedSemaphore(max_concurrent_starts) if max_concurrent_starts > 0 else None

    def reset(self, episodes: list[EpisodeStart]) -> list[Observation]:
        def start(episode: EpisodeStart) -> Observation:
            task = {"id": episode.task.id, **({"kit": dict(episode.task.kit)} if episode.task.kit else {})}
            body = {"episode_id": episode.episode_id, "seed": episode.seed, "task": task}
            home = self._assign(episode.episode_id)
            try:
                with self._starting or contextlib.nullcontext():
                    return Observation.from_dict(self._request(home, "POST", "/episodes", body, _START_TIMEOUT_S))
            except MineflayerError:
                self._release(episode.episode_id)
                raise

        return list(self._pool.map(start, episodes))

    def step(self, moves: list[tuple[str, Action]]) -> list[Observation]:
        def act(move: tuple[str, Action]) -> Observation:
            episode_id, action = move
            budget = self.action_budget(action)
            body = {"action": action.name, "args": action.args, "timeout_s": budget}
            home = self._home(episode_id)
            return Observation.from_dict(self._request(home, "POST", f"/episodes/{episode_id}/act", body, budget))

        return list(self._pool.map(act, moves))

    def close(self, episode_ids: list[str]) -> None:
        for episode_id in episode_ids:
            self._request(self._home(episode_id), "DELETE", f"/episodes/{episode_id}", None, _HTTP_SLACK_S)
            self._release(episode_id)

    def action_budget(self, action: Action) -> float:
        """Seconds an action may run before it fails as timed out: `action_timeout`, raised for the actions whose
        game time is longer by design (a wait, a furnace run)."""
        if action.name == "wait":
            return max(self.action_timeout, action.args["seconds"] + 15)
        if action.name == "smelt":
            return max(self.action_timeout, _SECONDS_PER_SMELT * action.args["count"] + 30)
        return self.action_timeout

    def _assign(self, episode_id: str) -> str:
        """The sidecar holding the fewest of this backend's live episodes, first listed on a tie."""
        with self._lock:
            load = dict.fromkeys(self.urls, 0)
            for home in self._homes.values():
                load[home] += 1
            home = min(self.urls, key=load.__getitem__)
            self._homes[episode_id] = home
            return home

    def _home(self, episode_id: str) -> str:
        """The episode's sidecar; an id this backend did not start goes to the first, which answers for it."""
        with self._lock:
            return self._homes.get(episode_id, self.urls[0])

    def _release(self, episode_id: str) -> None:
        with self._lock:
            self._homes.pop(episode_id, None)

    def _request(self, url: str, method: str, path: str, body: dict | None, budget: float) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            url + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=budget + _HTTP_SLACK_S) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read()).get("error", "")
            except (json.JSONDecodeError, AttributeError):
                detail = ""
            raise MineflayerError(f"sidecar {method} {path} answered {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise MineflayerError(f"sidecar at {url} unreachable for {method} {path}: {error}") from error
