"""Episode JSONL step logger and Halo-compatible SFT trajectory exporter."""

import json
from datetime import UTC, datetime
from pathlib import Path


def _utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


class EpisodeLogger:
    """Appends one JSONL record per turn for offline inspection and dataset building."""

    def __init__(self, log_dir: str | Path, task: str, seed: int, episode_id: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{task}_seed{seed}_{_utc_stamp()}_{episode_id[:8]}"
        self.steps_path = self.log_dir / f"{stem}.steps.jsonl"
        self.sft_path = self.log_dir / f"{stem}.sft.jsonl"

    def write_step(self, record: dict) -> None:
        with self.steps_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_sft_episode(
    messages: list[dict],
    tools: list[dict],
    score: dict,
    out_path: str | Path,
    model: str = "",
    seed: int | None = None,
    episode_id: str = "",
) -> Path:
    """Write one completed episode in OpenAI chat+tools JSONL format for Halo SFT."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "messages": messages,
        "tools": tools,
        "metadata": {
            "task": score.get("task"),
            "model": model,
            "seed": seed,
            "episode_id": episode_id,
            "objective": score.get("objective"),
            "root_reached": score.get("root_reached"),
            "milestones_reached": score.get("milestones_reached", []),
            "turns": score.get("turns"),
            "false_claims": score.get("false_claims"),
            "invalid_actions": score.get("invalid_actions"),
            "deaths": score.get("deaths"),
        },
    }
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
