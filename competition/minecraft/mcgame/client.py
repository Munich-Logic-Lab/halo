"""Client for the game service's HTTP API, standard library only so it runs inside the Halo image."""

import json
import urllib.error
import urllib.request


class GameServiceError(RuntimeError):
    """The service refused a request; the message carries its status and error text."""


class GameClient:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict:
        return self._call("GET", "/v1/health")

    def tools(self) -> list[dict]:
        return self._call("GET", "/v1/tools")

    def reset(self, episodes: list[dict]) -> list[dict]:
        """Start episodes, each `{"task": id, "seed": int}`."""
        return self._call("POST", "/v1/reset", {"episodes": episodes})

    def step(self, steps: list[dict]) -> list[dict]:
        """Send one tool call per episode, each `{"episode_id", "tool", "args"}`."""
        return self._call("POST", "/v1/step", {"steps": steps})

    def score(self, episode_ids: list[str]) -> list[dict]:
        return self._call("POST", "/v1/score", {"episode_ids": episode_ids})

    def close(self, episode_ids: list[str]) -> list[dict]:
        return self._call("POST", "/v1/close", {"episode_ids": episode_ids})

    def _call(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.base_url + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise GameServiceError(f"{method} {path} returned {error.code}: {detail}") from error
