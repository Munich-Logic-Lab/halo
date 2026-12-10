"""Halo environment `minecraft`: async GRPO episodes played through the game service's HTTP API.

The model makes one native tool call per turn. Each call goes to the service for the episode's game, and the
service's text reply is the tool result. The grade is the service's milestone objective, with false goal
claims, deaths, damage and turns short of air priced as shaping. The objective counts every milestone ever
reached, so without those charges a player that dies after smelting iron loses nothing but turns.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from mcgame.actions import TOOL_SCHEMAS
from mcgame.client import GameClient, GameServiceError
from mcgame.history import replies_to_shorten, shortened_reply

from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolArgumentError, ToolParameter

GAME_EPISODE_KEY = "game_episode_id"
GAME_SCORE_KEY = "game_score"
GAME_DONE_KEY = "game_done"
SURVIVAL_KEY = "game_survival"  # health and air as the last reply left them, and what the episode lost so far
LOW_AIR = 10  # of 20: the game interrupts an action when air falls below it
FULL_HEALTH = 20.0


def _game_episode(trajectory: Trajectory | None) -> str:
    if trajectory is None or GAME_EPISODE_KEY not in trajectory.info:
        raise RuntimeError("a Minecraft tool ran outside an episode binding; it has no game to act on")
    return trajectory.info[GAME_EPISODE_KEY]


def _survival(observation: dict) -> dict:
    return {
        "health": float(observation.get("health", FULL_HEALTH)),
        "deaths": int(observation.get("stats", {}).get("deaths", 0)),
        "hp_lost": 0.0,
        "low_air_turns": 0,
    }


def _account_step(survival: dict, observation: dict) -> None:
    """Add one reply's damage to `survival`: health it dropped, and all the health left at a death, since the
    respawn's full bar says nothing of the hit that killed. A turn ending under LOW_AIR counts once."""
    deaths = int(observation.get("stats", {}).get("deaths", survival["deaths"]))
    health = float(observation.get("health", FULL_HEALTH))
    if deaths > survival["deaths"]:
        survival["hp_lost"] += survival["health"] + FULL_HEALTH * (deaths - survival["deaths"] - 1)
    else:
        survival["hp_lost"] += max(0.0, survival["health"] - health)
    survival["low_air_turns"] += int(observation.get("air", 20) < LOW_AIR)
    survival["health"], survival["deaths"] = health, deaths


class MinecraftEnvironment(AsyncNativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 400
    SHAPING_COMPONENTS = ("false_claims", "solve_speed", "deaths", "damage", "low_air")

    def __init__(
        self,
        service_url: str,
        false_claim_penalty: float = 0.1,
        request_timeout: float = 600.0,
        keep_last_observations: int = 0,
        solve_speed_bonus: float = 0.0,
        death_penalty: float = 0.0,
        damage_penalty: float = 0.0,
        low_air_penalty: float = 0.0,
        end_on_death: bool = False,
        **kwargs,
    ):
        """`service_url` is the game service's base URL. `false_claim_penalty` is charged per `done` the game did not
        confirm. `keep_last_observations` > 0 keeps that many latest game replies whole and cuts older ones to their
        first line, as the agent loop's flag of the same name does; 0 keeps the full history. `solve_speed_bonus` pays a
        solved episode up to that much more the fewer of `max_turns` it used. `death_penalty` is charged per death,
        `damage_penalty` per 20 health lost (mobs, drowning, lava, falls), `low_air_penalty` per turn that ends with
        air under 10, and `end_on_death` ends the episode at its first death, so no rollout spends its turns rebuilding
        from nothing. All of these train only: the eval scores the objective."""
        require_finite(
            type(self).__name__,
            ge=0,
            false_claim_penalty=false_claim_penalty,
            solve_speed_bonus=solve_speed_bonus,
            death_penalty=death_penalty,
            damage_penalty=damage_penalty,
            low_air_penalty=low_air_penalty,
        )
        if not isinstance(end_on_death, bool):
            raise ValueError(f"end_on_death must be a bool, got {end_on_death!r}")
        if isinstance(keep_last_observations, bool) or not isinstance(keep_last_observations, int):
            raise ValueError(f"keep_last_observations must be an int, got {keep_last_observations!r}")
        if keep_last_observations < 0:
            raise ValueError(f"keep_last_observations must be 0 (full history) or more, got {keep_last_observations}")
        self.client = GameClient(service_url, timeout=request_timeout)
        self.false_claim_penalty = false_claim_penalty
        self.solve_speed_bonus = solve_speed_bonus
        self.death_penalty = death_penalty
        self.damage_penalty = damage_penalty
        self.low_air_penalty = low_air_penalty
        self.end_on_death = end_on_death
        self.keep_last_observations = keep_last_observations
        # A cut reply makes each turn's prompt no prefix of the next one's, so Halo trains per-turn rows.
        self.rewrites_history_in_view = keep_last_observations > 0
        kwargs.setdefault("max_tool_calls_per_turn", 1)  # the contract runs one call per turn
        super().__init__(tool_registry=self._build_registry(), **kwargs)

    def verify_backend(self) -> None:
        super().verify_backend()
        health = self.client.health()
        if not health.get("ok"):
            raise RuntimeError(f"game service at {self.client.base_url} is not healthy: {health}")

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        view = super().observation_view(messages)
        shorten = replies_to_shorten([message.role for message in view], self.keep_last_observations)
        return [
            replace(message, content=shortened_reply(message.content)) if index in shorten else message
            for index, message in enumerate(view)
        ]

    async def _reset_single_async(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        ctx = context or {}
        if "task" not in ctx:
            raise ValueError(
                "a Minecraft episode needs the dataset's `task` column in context; add `task` and `seed` "
                "to context_fields"
            )
        (reply,) = await asyncio.to_thread(self.client.reset, [{"task": ctx["task"], "seed": int(ctx.get("seed", 0))}])
        trajectory = self._init_trajectory(
            [{"role": "user", "content": f"{reply['task_prompt']}\n\n{reply['text']}"}],
            context,
            system_prompt=reply["system_prompt"],
            extra_info=initial_tool_counters(self.tool_budgets),
        )
        trajectory.info.update(
            {
                GAME_EPISODE_KEY: reply["episode_id"],
                GAME_SCORE_KEY: reply["score"],
                GAME_DONE_KEY: reply["done"],
                SURVIVAL_KEY: _survival(reply["observation"]),
            }
        )
        return trajectory

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        outcome = await super()._step_single_async(trajectory, action, context)
        if trajectory.info.get(GAME_DONE_KEY) and not outcome.done:
            trajectory.info[COMPLETED_KEY] = bool(trajectory.info[GAME_SCORE_KEY]["root_reached"])
            outcome = StepOutcome(
                trajectory=trajectory, reward=outcome.reward, done=True, truncated=False, info=outcome.info
            )
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if trajectory.info.get(EPISODE_INVALID_KEY):
            return EpisodeGrade(0.0)
        score = trajectory.info[GAME_SCORE_KEY]
        survival = trajectory.info[SURVIVAL_KEY]
        turns_left = max(0.0, 1.0 - score["turns"] / self.max_turns) if score["root_reached"] else 0.0
        return EpisodeGrade(
            score["objective"],
            shaping={
                "false_claims": -self.false_claim_penalty * score["false_claims"],
                "solve_speed": self.solve_speed_bonus * turns_left,
                "deaths": -self.death_penalty * score["deaths"],
                "damage": -self.damage_penalty * survival["hp_lost"] / FULL_HEALTH,
                "low_air": -self.low_air_penalty * survival["low_air_turns"],
            },
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        score = trajectory.info.get(GAME_SCORE_KEY)
        if score is not None:
            metrics.update(
                {
                    "outcome/root_reached": float(score["root_reached"]),
                    # The framework's solve flag: the trainer slices it into task/<name>/solve_rate
                    # and the eval rounds read their verdicts from it.
                    "outcome/solve_rate": float(score["root_reached"]),
                    "outcome/milestones_reached": float(len(score["milestones_reached"])),
                    "episode/false_claims": float(score["false_claims"]),
                    "episode/invalid_actions": float(score["invalid_actions"]),
                    "episode/deaths": float(score["deaths"]),
                }
            )
        survival = trajectory.info.get(SURVIVAL_KEY)
        if survival is not None:
            metrics.update(
                {"episode/hp_lost": survival["hp_lost"], "episode/low_air_turns": float(survival["low_air_turns"])}
            )
            trajectory.info.setdefault("slices", {})["task"] = score["task"]
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None and GAME_EPISODE_KEY in trajectory.info:
            self.client.close([trajectory.info[GAME_EPISODE_KEY]])

    def _build_registry(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        for schema in TOOL_SCHEMAS:
            function = schema["function"]
            parameters = function["parameters"]
            registry.register(
                NativeTool(
                    name=function["name"],
                    description=function["description"],
                    parameters=[
                        ToolParameter(
                            name=name,
                            type=spec.get("type"),
                            description=spec.get("description", ""),
                            enum=spec.get("enum"),
                            required=name in parameters["required"],
                        )
                        for name, spec in parameters["properties"].items()
                    ],
                    handler=self._tool_handler(function["name"]),
                    input_schema=parameters,
                )
            )
        return registry

    def _tool_handler(self, tool: str):
        def run(**args) -> str:
            trajectory = self.active_trajectory()
            try:
                (reply,) = self.client.step([{"episode_id": _game_episode(trajectory), "tool": tool, "args": args}])
            except (GameServiceError, OSError) as error:
                trajectory.info[EPISODE_INVALID_KEY] = True
                trajectory.info[EPISODE_INVALID_REASON_KEY] = f"game service: {error}"
                trajectory.info[GAME_DONE_KEY] = True
                raise
            trajectory.info[GAME_SCORE_KEY] = reply["score"]
            survival = trajectory.info[SURVIVAL_KEY]
            deaths_before = survival["deaths"]
            _account_step(survival, reply["observation"])
            trajectory.info[GAME_DONE_KEY] = reply["done"] or (
                self.end_on_death and survival["deaths"] > deaths_before
            )
            if not reply["action_valid"]:
                raise ToolArgumentError(reply["text"])
            return reply["text"]

        return run


def build_minecraft_environment(env_config: dict[str, Any]) -> MinecraftEnvironment:
    return MinecraftEnvironment(**env_config)
