"""Check one SFT warm-start row against Halo's own masking: it must train the row's last turn, reasoning and call.

    python competition/minecraft/deploy/sft_row_check.py <dataset dir>/train.jsonl

Runs in the Halo image on CPU. It loads the last row through `datasets`, as Halo does, renders it with Halo's
`render_conversation` and fails unless that text equals the row rendered straight from its JSON (Arrow fills missing
message keys with nulls). It then resolves the completion spans as the SFT collator does under
`train_on_last_assistant_only` and fails unless exactly the last turn trains: its reasoning, its call and the
`<|call|>` that ends it, and no token of the history before it. It also fails when the `minecraft` environment would
hand the engine other tool schemas than the row carries.
"""

import json
import logging
import sys
from pathlib import Path

import yaml
from datasets import load_dataset
from halo_env.minecraft_environment import MinecraftEnvironment
from mcgame.actions import TOOL_SCHEMAS
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.chat_render import render_conversation
from halo.data.completion_spans import PADDED_SPAN_POLICY, resolve_completion_spans, resolve_span_bounds
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

logger = logging.getLogger(__name__)

CONFIG = Path(__file__).resolve().parents[1] / "halo_env/configs/gptoss-20b-minecraft-sft-warmstart.yaml"


def _check_one(label: str, raw: dict, loaded: dict, tokenizer, config: dict, eos: list[int]) -> list[str]:
    fields = {key: config[key] for key in ("conversation_field", "tools_field", "reasoning_effort_field")}
    text = render_conversation(tokenizer, loaded[fields["conversation_field"]], loaded, **fields)
    direct = tokenizer.apply_chat_template(
        raw[fields["conversation_field"]],
        tools=json.loads(raw[fields["tools_field"]]),
        reasoning_effort=raw[fields["reasoning_effort_field"]],
        tokenize=False,
    )
    problems = [] if text == direct else [f"[{label}] Halo's render of the loaded row differs from the row as written"]
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    marker = config["assistant_message_template"]
    starts, ends = resolve_completion_spans(
        ids,
        tokenize_response_template(marker, tokenizer),
        eos,
        train_on_last_assistant_only=True,
        span_bounds=resolve_span_bounds(tokenizer, marker, eos),
        **PADDED_SPAN_POLICY,
    )
    if len(starts) != 1 or ends[0] < 0:
        raise SystemExit(f"[{label}] expected one trained span, got starts={starts} ends={ends}")
    trained = tokenizer.decode(ids[starts[0] : ends[0] + 1])
    history = tokenizer.decode(ids[: starts[0]])
    target = raw[fields["conversation_field"]][-1]
    call = target["tool_calls"][0]["function"]
    logger.info("[%s] row: %d tokens, trained %d:\n%s\n", label, len(ids), ends[0] + 1 - starts[0], trained)
    if target["content"] and target["content"] not in trained:
        problems.append(f"[{label}] the reasoning is not trained")
    if f"functions.{call['name']}" not in trained or not trained.endswith("<|call|>"):
        problems.append(f"[{label}] the call through <|call|> is not trained")
    if target["content"] and target["content"] in history:
        problems.append(f"[{label}] the reasoning also sits in the untrained history")
    schemas = MinecraftEnvironment(service_url="http://127.0.0.1:9").get_tools_schema()
    if schemas != TOOL_SCHEMAS or json.loads(raw[fields["tools_field"]]) != TOOL_SCHEMAS:
        problems.append(f"[{label}] the row's tools, the environment's and mcgame's TOOL_SCHEMAS differ")
    return problems


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)  # an import configures it first
    config = yaml.safe_load(CONFIG.read_text())
    path = Path(sys.argv[1])
    raw_lines = [json.loads(line) for line in path.read_text().splitlines()]
    ds = load_dataset("json", data_files=str(path), split="train")  # as Halo loads it, through Arrow
    model = config["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model)  # the stops come from its configs too
    tokenizer.chat_template = (Path.cwd() / config["chat_template"]).read_text()
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(model), GenerationConfig.from_pretrained(model))

    checks: list[tuple[str, int]] = [("last", len(raw_lines) - 1)]
    for step_target, label in ((0, "portal_step0_place"), (1, "portal_step1_scan")):
        idx = next(
            (i for i, r in enumerate(raw_lines) if r.get("task") == "portal_frame_drill" and r.get("step") == step_target),
            None,
        )
        if idx is not None and idx != len(raw_lines) - 1:
            checks.append((label, idx))

    problems: list[str] = []
    for label, idx in checks:
        problems.extend(_check_one(label, raw_lines[idx], ds[idx], tokenizer, config, eos))
    if problems:
        raise SystemExit("; ".join(problems))
    logger.info("OK: Halo renders all checked rows (%d) as written, trains last turn whole and none of history", len(checks))


if __name__ == "__main__":
    main()
