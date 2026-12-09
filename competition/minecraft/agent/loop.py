"""Agentic loop driving mcgame's HTTP contract from an OpenAI-compatible chat model.

Uses the exact system prompt, task prompt and 14 tool schemas served by mcgame so standalone
episodes match Halo's MinecraftEnvironment 1:1.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mcgame.client import GameClient, GameServiceError

from agent.llm_client import LLMClientBase, ToolCall
from agent.logger import EpisodeLogger, save_sft_episode

NO_TOOL_NUDGE = "Call exactly one tool to advance your goal."


@dataclass(frozen=True)
class StepEvent:
    turn: int
    tool: str
    args: dict | None
    action_valid: bool
    reasoning: str
    content: str
    observation_text: str
    goals: list[dict]
    objective: float
    score: dict
    done: bool
    note: str = ""


@dataclass(frozen=True)
class AgentConfig:
    task: str = "iron_age"
    seed: int = 0
    model: str = ""
    max_turns: int | None = None
    # Replace the task's own turn cap and game-time budget in the service; None keeps the task's values.
    task_max_turns: int | None = None
    task_time_budget_s: float | None = None
    history_turns: int = 20
    keep_last_observations: int = 6
    max_no_tool_retries: int = 2
    on_step: Callable[[StepEvent], None] | None = None


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: str
    task: str
    seed: int
    turns: int
    done: bool
    score: dict
    messages: list[dict] = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)
    steps_log_path: Path | None = None
    sft_log_path: Path | None = None


def compact_messages(messages: list[dict], history_turns: int, keep_last_observations: int = 0) -> list[dict]:
    """Keep the system prompt, initial task prompt, and the trailing `history_turns` assistant turns.

    Always slices at an assistant-message boundary so no tool message is ever orphaned. When
    `keep_last_observations > 0`, older tool results in the kept window are shortened to their first line.
    """
    if history_turns <= 0 or len(messages) <= 2:
        window = list(messages)
    else:
        assistant_indices = [idx for idx, msg in enumerate(messages) if idx >= 2 and msg.get("role") == "assistant"]
        if len(assistant_indices) <= history_turns:
            window = list(messages)
        else:
            cutoff = assistant_indices[-history_turns]
            window = [*messages[:2], *messages[cutoff:]]

    if keep_last_observations <= 0:
        return window
    tool_indices = [idx for idx, msg in enumerate(window) if msg.get("role") == "tool"]
    shorten = set(tool_indices[:-keep_last_observations])
    if not shorten:
        return window
    return [
        {**msg, "content": (msg["content"].splitlines()[0] if msg["content"] else "") + " [older state omitted]"}
        if idx in shorten
        else msg
        for idx, msg in enumerate(window)
    ]


def _assistant_tool_message(call: ToolCall, content: str) -> dict:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
        ],
    }


def _parse_call_arguments(call: ToolCall) -> tuple[dict | None, str | None]:
    try:
        parsed = json.loads(call.raw_arguments)
    except json.JSONDecodeError as error:
        return None, f"Invalid JSON arguments for {call.name}: {error}. Pass a valid JSON object."
    if not isinstance(parsed, dict):
        return None, f"Arguments for {call.name} must be a JSON object, got {type(parsed).__name__}."
    return parsed, None


def run_episode(
    game_client: GameClient,
    llm_client: LLMClientBase,
    config: AgentConfig,
    log_dir: str | Path | None = None,
) -> EpisodeResult:
    """Run one full Minecraft episode through `game_client` driven by `llm_client`."""
    tools = game_client.tools()
    start = {"task": config.task, "seed": config.seed}
    if config.task_max_turns is not None:
        start["max_turns"] = config.task_max_turns
    if config.task_time_budget_s is not None:
        start["time_budget_s"] = config.task_time_budget_s
    (initial,) = game_client.reset([start])
    episode_id = initial["episode_id"]
    score = initial["score"]
    done = bool(initial["done"])
    turns = int(initial["turns"])
    goals = initial["goals"]
    last_text = initial["text"]

    messages: list[dict] = [
        {"role": "system", "content": initial["system_prompt"]},
        {"role": "user", "content": f"{initial['task_prompt']}\n\n{initial['text']}"},
    ]
    logger = EpisodeLogger(log_dir, config.task, config.seed, episode_id) if log_dir is not None else None
    no_tool_streak = 0
    local_steps = 0

    try:
        while not done and (config.max_turns is None or turns < config.max_turns):
            window = compact_messages(messages, config.history_turns, config.keep_last_observations)
            reply = llm_client.chat(window, tools)

            if not reply.tool_calls:
                no_tool_streak += 1
                messages.append({"role": "assistant", "content": reply.content})
                if no_tool_streak > config.max_no_tool_retries:
                    break
                messages.append({"role": "user", "content": NO_TOOL_NUDGE})
                event = StepEvent(
                    turn=turns,
                    tool="",
                    args=None,
                    action_valid=False,
                    reasoning=reply.reasoning,
                    content=reply.content,
                    observation_text=NO_TOOL_NUDGE,
                    goals=goals,
                    objective=float(score["objective"]),
                    score=score,
                    done=done,
                    note=f"no tool call emitted (retry {no_tool_streak}/{config.max_no_tool_retries})",
                )
                if logger is not None:
                    logger.write_step(_event_to_record(episode_id, config, local_steps, event))
                if config.on_step is not None:
                    config.on_step(event)
                local_steps += 1
                continue

            no_tool_streak = 0
            call = reply.tool_calls[0]
            extra_note = ""
            if len(reply.tool_calls) > 1:
                extra_note = f"ignored {len(reply.tool_calls) - 1} extra tool call(s); contract runs one per turn"

            messages.append(_assistant_tool_message(call, reply.content))
            parsed_args, arg_error = _parse_call_arguments(call)

            if arg_error is not None:
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": arg_error})
                event = StepEvent(
                    turn=turns,
                    tool=call.name,
                    args=None,
                    action_valid=False,
                    reasoning=reply.reasoning,
                    content=reply.content,
                    observation_text=arg_error,
                    goals=goals,
                    objective=float(score["objective"]),
                    score=score,
                    done=done,
                    note=extra_note or "malformed JSON arguments",
                )
                if logger is not None:
                    logger.write_step(_event_to_record(episode_id, config, local_steps, event))
                if config.on_step is not None:
                    config.on_step(event)
                local_steps += 1
                continue

            (step_reply,) = game_client.step([{"episode_id": episode_id, "tool": call.name, "args": parsed_args}])
            turns = int(step_reply["turns"])
            done = bool(step_reply["done"])
            score = step_reply["score"]
            goals = step_reply["goals"]
            last_text = step_reply["text"]
            tool_content = f"{last_text}\n({extra_note})" if extra_note else last_text

            messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": tool_content})
            event = StepEvent(
                turn=turns,
                tool=call.name,
                args=parsed_args,
                action_valid=bool(step_reply["action_valid"]),
                reasoning=reply.reasoning,
                content=reply.content,
                observation_text=last_text,
                goals=goals,
                objective=float(step_reply["objective"]),
                score=score,
                done=done,
                note=extra_note,
            )
            if logger is not None:
                logger.write_step(_event_to_record(episode_id, config, local_steps, event))
            if config.on_step is not None:
                config.on_step(event)
            local_steps += 1
    finally:
        try:
            (final_score,) = game_client.close([episode_id])
            score = final_score
        except GameServiceError:
            pass

    sft_path = None
    if logger is not None:
        sft_path = save_sft_episode(
            messages, tools, score, logger.sft_path, model=config.model, seed=config.seed, episode_id=episode_id
        )
    return EpisodeResult(
        episode_id=episode_id,
        task=config.task,
        seed=config.seed,
        turns=turns,
        done=done,
        score=score,
        messages=messages,
        tools=tools,
        steps_log_path=logger.steps_path if logger is not None else None,
        sft_log_path=sft_path,
    )


def _event_to_record(episode_id: str, config: AgentConfig, step_index: int, event: StepEvent) -> dict:
    return {
        "step": step_index,
        "turn": event.turn,
        "episode_id": episode_id,
        "task": config.task,
        "seed": config.seed,
        "model": config.model,
        "tool": event.tool,
        "args": event.args,
        "action_valid": event.action_valid,
        "reasoning": event.reasoning,
        "content": event.content,
        "observation_text": event.observation_text,
        "goals": event.goals,
        "objective": event.objective,
        "score": event.score,
        "done": event.done,
        "note": event.note,
    }
