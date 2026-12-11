"""The game service: episodes, goal trees and scores on top of one backend, independent of transport.

World actions go to the backend; goal actions (`plan`, `done`, `drop`) and malformed calls never reach it.
"""

import threading
import uuid
from dataclasses import dataclass, field, replace

from mcgame.actions import TOOL_SCHEMAS, Action, ActionError, parse_action
from mcgame.backend import BackendBase, EpisodeStart
from mcgame.goals import GoalError, GoalTree
from mcgame.observation import ActionResult, Observation, clock, render_observation
from mcgame.scoring import EpisodeScore
from mcgame.tasks import Task, get_task

SYSTEM_PROMPT = """You play Minecraft through tools. Each turn, call exactly one tool.

World tools (goto, explore, mine, craft, smelt, place, use, equip, attack, eat, wait, scan) act in the game and run \
until they finish or fail. After each one you see the result and the new game state (nearby blocks include their \
nearest `(x y z, dist)` coordinates; use `scan` to inspect the block you are looking at and exact nearby coordinates).

You keep a goal tree. The root goal `g` is your task. Break goals into subgoals with `plan`, close them with \
`done`, and abandon ones that no longer make sense with `drop`, then plan another way. Subgoal ids extend the \
parent's id: the first subgoal of `g` is `g.1`, its first subgoal `g.1.1`.

A subgoal may carry a check the game can verify:
  {"has": {"iron_ingot": 3}}        you hold at least these items
  {"dimension": "nether"}           you are in this dimension (overworld, nether, end)
  {"stat": {"obtained:blaze_rod": 6}}  a counter is at least this value; counters are obtained:<item>, \
killed:<entity>, entered:<dimension> and deaths
  {"all": [...]} or {"any": [...]}  combine checks
A goal with a check closes by itself as soon as the game confirms it. Calling `done` on a goal the game does \
not confirm counts against you, so claim only what the last state shows.

Item, block and entity names are Minecraft ids such as oak_log, iron_ingot, blaze, ender_dragon."""


@dataclass
class _Episode:
    id: str
    task: Task
    tree: GoalTree
    score: EpisodeScore
    observation: Observation
    turns: int = 0
    done: bool = False
    action_valid: bool = True  # False when the last call was refused before reaching the game
    lock: threading.Lock = field(default_factory=threading.Lock)


def _requested_task(request: dict) -> Task:
    overrides = {key: request[key] for key in ("max_turns", "time_budget_s") if request.get(key) is not None}
    return replace(get_task(request["task"]), **overrides)


class EpisodeError(KeyError):
    """A request for an episode the service does not hold, or one that has ended."""


class GameService:
    def __init__(self, backend: BackendBase):
        self.backend = backend
        self._episodes: dict[str, _Episode] = {}
        self._registry_lock = threading.Lock()

    def tools(self) -> list[dict]:
        return TOOL_SCHEMAS

    def reset(self, requests: list[dict]) -> list[dict]:
        """Start one episode per request `{"task": id, "seed": int}`; return each episode's id and first turn.

        A request may also set `max_turns` and `time_budget_s`, replacing the task's own cap and budget for that
        episode; without them the task's values hold."""
        starts = [EpisodeStart(uuid.uuid4().hex, _requested_task(r), int(r.get("seed", 0))) for r in requests]
        observations = self.backend.reset(starts)
        replies = []
        for start, observation in zip(starts, observations, strict=True):
            episode = _Episode(
                start.episode_id,
                start.task,
                GoalTree(start.task.goal, start.task.check),
                EpisodeScore(start.task),
                observation,
            )
            episode.score.update(observation)
            episode.tree.update(observation)
            with self._registry_lock:
                self._episodes[episode.id] = episode
            replies.append(
                {
                    "episode_id": episode.id,
                    "system_prompt": SYSTEM_PROMPT,
                    "task_prompt": f"Task: {start.task.goal}\nYou have {clock(start.task.time_budget_s)} of game time; "
                    "the world only runs while an action runs.",
                    **self._reply(episode, []),
                }
            )
        return replies

    def step(self, requests: list[dict]) -> list[dict]:
        """Run one tool call per request `{"episode_id", "tool": name, "args": {...}}`; return each next turn."""
        ids = [r["episode_id"] for r in requests]
        if len(set(ids)) != len(ids):
            raise EpisodeError("a step batch names an episode more than once; send one tool call per episode")
        episodes = [self._get_open(episode_id) for episode_id in ids]
        # Lock in id order so two concurrent batches over the same episodes cannot deadlock.
        for episode in sorted(episodes, key=lambda e: e.id):
            episode.lock.acquire()
        try:
            notes: dict[str, list[str]] = {episode.id: [] for episode in episodes}
            world_moves: list[tuple[_Episode, Action]] = []
            for episode, request in zip(episodes, requests, strict=True):
                episode.turns += 1
                episode.action_valid = True
                try:
                    action = parse_action(request["tool"], request.get("args"))
                except ActionError as error:
                    self._refuse(episode, str(error))
                    continue
                if action.is_world_action:
                    world_moves.append((episode, action))
                else:
                    self._run_goal_action(episode, action)
            if world_moves:
                observations = self.backend.step([(episode.id, action) for episode, action in world_moves])
                for (episode, _), observation in zip(world_moves, observations, strict=True):
                    episode.observation = observation
                    closed = episode.tree.update(observation)
                    reached = episode.score.update(observation)
                    if closed:
                        notes[episode.id].append("goals confirmed by the game: " + ", ".join(closed))
                    if reached:
                        notes[episode.id].append("milestones reached: " + ", ".join(reached))
            replies = []
            for episode in episodes:
                episode.done = (
                    episode.score.root_reached
                    or episode.observation.game_time >= episode.task.time_budget_s
                    or episode.turns >= episode.task.max_turns
                )
                replies.append(self._reply(episode, notes[episode.id]))
            return replies
        finally:
            for episode in episodes:
                episode.lock.release()

    def score(self, episode_ids: list[str]) -> list[dict]:
        return [self._score(self._get(episode_id)) for episode_id in episode_ids]

    def close(self, episode_ids: list[str]) -> list[dict]:
        """End episodes and free their backend resources; return their final scores."""
        with self._registry_lock:
            episodes = [self._episodes.pop(episode_id, None) for episode_id in episode_ids]
        held = [episode for episode in episodes if episode is not None]
        self.backend.close([episode.id for episode in held])
        return [self._score(episode) for episode in held]

    def _run_goal_action(self, episode: _Episode, action: Action) -> None:
        try:
            if action.name == "plan":
                ids = episode.tree.plan(action.args["parent"], action.args["subgoals"])
                message = "added " + ", ".join(ids)
            elif action.name == "done":
                message = episode.tree.claim_done(action.args["goal"], episode.observation)
            else:
                message = episode.tree.drop(action.args["goal"], action.args["reason"])
        except GoalError as error:
            self._refuse(episode, str(error))
            return
        self._set_result(episode, True, message)
        episode.score.update(episode.observation)

    def _refuse(self, episode: _Episode, message: str) -> None:
        episode.action_valid = False
        episode.score.invalid_actions += 1
        self._set_result(episode, False, message)

    @staticmethod
    def _set_result(episode: _Episode, ok: bool, message: str) -> None:
        episode.observation.result = ActionResult(ok=ok, message=message)

    def _reply(self, episode: _Episode, notes: list[str]) -> dict:
        text = "\n".join(
            [
                render_observation(episode.observation, episode.task.time_budget_s),
                *notes,
                "goals:",
                episode.tree.render(),
            ]
        )
        return {
            "episode_id": episode.id,
            "text": text,
            "observation": episode.observation.to_dict(),
            "goals": episode.tree.to_dict(),
            "turns": episode.turns,
            "done": episode.done,
            "action_valid": episode.action_valid,
            "objective": episode.score.objective,
            "score": self._score(episode),
        }

    def _score(self, episode: _Episode) -> dict:
        return {"episode_id": episode.id, "turns": episode.turns, **episode.score.to_dict(episode.tree.false_claims)}

    def _get(self, episode_id: str) -> _Episode:
        with self._registry_lock:
            episode = self._episodes.get(episode_id)
        if episode is None:
            raise EpisodeError(f"no episode {episode_id!r}; it was never started or is already closed")
        return episode

    def _get_open(self, episode_id: str) -> _Episode:
        episode = self._get(episode_id)
        if episode.done:
            raise EpisodeError(f"episode {episode_id} has ended; read its score and close it")
        return episode
