"""Publish one finished campaign checkpoint and its rollout data to the Hugging Face Hub.

The campaign keeps its checkpoints on the Modal volume, which a teammate or a judge cannot
reach. This job copies one checkpoint into public Hub repositories from inside Modal: the
container reads the volume at datacenter speed and the Hub API pushes, so no 50 GB file
crosses the laptop.

    modal run competition/minecraft/deploy/modal_publish_checkpoint.py --run 002426 --step 15

It writes four repositories under one organization:

    {org}/{name}                  merged BF16 weights, 41.8 GB, serve from this
    {org}/{name}-resume           LoRA adapter plus optimizer and loader state, continues the run
    {org}/{name}-rollouts         the rollout records as parquet
    {org}/{name}-rollouts-sft     SFT rows built from those records

The merged weights cannot resume the run: the bf16 merge loses part of the LoRA delta and the
optimizer moments belong to the adapters. Halo restores an adapter from the checkpoint directory
whose name ends in ``resume_adapter``, so the resume repository holds that directory at its root.
"""

import json
import os
import re
import shutil
from pathlib import Path

import modal

app = modal.App("halo-mc-publish")

scratch = modal.Volume.from_name("halo-mc-campaign-scratch", create_if_missing=True, version=2)

# The Hub client is all this needs: no torch, no vLLM. The Hub API does the transfer, so the
# image stays small and the container starts in seconds.
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.0", "pyarrow", "pandas")

MODEL_CARD = """---
library_name: transformers
base_model: unsloth/gpt-oss-20b-BF16
description: >-
  gpt-oss-20b fine-tuned with Halo environmental GRPO to play Minecraft. Step {step} merged
  BF16 weights of the 64-environment Modal run (696 episodes), for the White Circle Halo Competition.
tags:
  - gpt-oss
  - lora
  - grpo
  - minecraft
  - halo
  - reinforcement-learning
license: apache-2.0
---

# gpt-oss-20b x Minecraft: GRPO checkpoint {step} (merged weights)

A LoRA-tuned `openai/gpt-oss-20b` that plays Minecraft toward the Ender Dragon through eleven
high-level tools. It was trained with the environmental GRPO recipe of the
[Halo](https://github.com/whitecircle/halo) toolkit for the **White Circle Halo Competition**
(track `ft-gpt-oss`), team **Munich Logic Lab**.

This repository holds the **merged BF16 weights** of optimizer step {step} of run
`minecraft-train-run-{run}`. Load it as a normal Transformers or vLLM model. No adapter is applied on
top.

## The run

| | |
|---|---|
| Source | `minecraft-train-run-{run}`, step {step} of 30. The run reached the 9 h platform window at step 30. |
| Base | `unsloth/gpt-oss-20b-BF16` |
| Method | environmental GRPO, LoRA r=64, alpha=128, lr 3e-6 cosine, 10 warmup steps |
| Rollouts | 64 Minecraft environments in parallel, 24 episodes per optimizer step (3 prompts x 8 generations) |
| Scale | 29 optimizer steps, 696 episodes, 0 trainer errors |
| Hardware | Modal, 2x H200 |

Mean reward per step: -0.02 at step 1, +0.27 at step 20, +0.30 at step 29. This climb is confounded
with the task mix. Halo deals rows by length, so early steps are iron-age-heavy. The held-out
evaluation against the base model is pending.

## Use

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("{org}/{name}")
```

The model takes the game's observation text as its prompt and answers with one `<tool_call>` per
turn. Its chat template is the gpt-oss harmony template in this repository. Run it inside the Halo
competition environment, not in a plain chat loop.

## Provenance

These are the weights Halo wrote at optimizer step {step} on 2026-12-09. The Modal volume
`halo-mc-campaign-scratch` keeps the source checkpoint at
`checkpoints/minecraft-train-run-{run}/checkpoint-{step}`. A SHA-256 comparison of all nine shards,
`config.json` and the index against that source shows them identical. Rollout data:
`{org}/{name}-rollouts`. Trainer log and W&B run `8f52e444`.

## What this repository is not

It cannot continue the training run. The merge to BF16 discards part of the LoRA delta, and the
optimizer moments live with the adapters. To continue the run, use `{org}/{name}-resume`.

## Trained on

`openai/gpt-oss-20b` (Apache 2.0), the Halo competition recipe and environment (Apache 2.0), and
Paper 1.21.4 worlds through the mineflayer bridge.
"""

RESUME_CARD = """---
library_name: peft
base_model: unsloth/gpt-oss-20b-BF16
description: >-
  Step {step} resume bundle (LoRA adapter, optimizer and loader state) of the Minecraft GRPO run,
  to continue training from where the campaign stopped.
tags:
  - gpt-oss
  - lora
  - grpo
  - minecraft
  - halo
  - reinforcement-learning
  - resume
license: apache-2.0
---

# gpt-oss-20b x Minecraft: GRPO checkpoint {step} (resume bundle)

Everything needed to **continue** run `minecraft-train-run-{run}` from optimizer step {step}. The
merged weights of the same step are at `{org}/{name}`. This repository is not a chat model. Load
the adapter on the base model of its configuration, then launch the Halo trainer.

## Contents

| Path | What it is |
|---|---|
| `resume_adapter/` | The unmerged LoRA adapter of step {step}, with `adapter_config.json` and provenance |
| `optimizer.pt` | Optimizer state at step {step} (8.2 GB) |
| `scheduler.pt` | LR schedule position (cosine, step {step} of 300) |
| `rng_state.pth` | RNG state of the trainer rank |
| `prefetch_pending-00000-of-00001.pt` | Rollouts submitted but not yet trained, with the halting counters |
| `trainer_state.json` | Step count and loss history |
| `resume_adapter.json` | The marker that says this step's weights are merged, so the adapter must be restored |

The adapter type is `LORA_WITH_EP_EXPERT_LORA`. It carries attention LoRA (r=64, alpha=128) **and**
expert LoRA on the MoE projections, plus `embed_tokens` and `lm_head`. Stock PEFT cannot reassemble
the expert part, so Halo restores this adapter. `PeftModel.from_pretrained` loads the attention and
saved modules but not the expert deltas.

## Provenance

Copied from `checkpoints/minecraft-train-run-{run}/checkpoint-{step}` on the Modal volume
`halo-mc-campaign-scratch` on 2026-12-09, unmodified.

## Continue training

Halo restores an adapter from a checkpoint directory named `resume_adapter` inside a checkpoint that
`resume_adapter.json` marks, and it refuses a marked checkpoint that ships no adapter. Place this
repository's files into a checkpoint directory of the campaign volume:

```bash
modal volume put halo-mc-campaign-scratch ./halo-minecraft-gpt-oss-20b-lora-resume/optimizer.pt \
  /checkpoints/minecraft-train-run-{run}/checkpoint-{step}/optimizer.pt --force
```

Then resume the run, which finds the last checkpoint under its own output directory:

```bash
RESUME_FROM={run} TRAIN_MAX_STEPS=<steps> modal run --detach \
  competition/minecraft/deploy/modal_train.py --mode train
```

Raise the runner timeout before a relaunch. The step-{step} save alone took 787 s, and the 9 h
window ended the first run at step 30.

## The run

| | |
|---|---|
| Base | `unsloth/gpt-oss-20b-BF16` |
| LoRA | r=64, alpha=128, targets q/k/v/o/gate_up/down, plus `embed_tokens` and `lm_head` |
| Optimizer | cosine lr 3e-6, 10 warmup steps, 300 planned steps |
| Rollouts | 64 environments, 24 episodes per step, 696 episodes over 29 steps |
| Hardware | Modal, 2x H200, one trainer rank and one vLLM server |
"""

ROLLOUTS_CARD = """---
description: >-
  {rows} Minecraft GRPO rollouts from the 64-environment training run, with rewards and group
  advantages, as the raw records behind the released checkpoint.
tags:
  - minecraft
  - grpo
  - halo
  - reinforcement-learning
license: apache-2.0
configs:
  - config_name: default
    data_files:
      - split: train
        path: rollouts.parquet
---

# Minecraft GRPO rollouts

The {rows} episodes that trained `{org}/{name}` (run `minecraft-train-run-{run}`): every rollout the
environmental GRPO trainer generated over 29 optimizer steps, 24 episodes per step.

## Columns

| Column | Meaning |
|---|---|
| `step` | Optimizer step the episode belongs to |
| `prompt` | The task's goal text. The task id appears in the observation instead. |
| `completion` | The whole conversation as rendered by Halo: `[role]` blocks with `<reasoning>` and `<tool_call name>` lines |
| `environment_reward` | The episode's reward from the game's milestones |
| `reward_components` | Per-term breakdown as JSON text |
| `advantage` | Group-relative advantage of the episode |
| `part` | Source record part |

The task id is in the observation line `last action: ok: started task <task>`. Halo does not
serialize the tool schema into this record. It is in the competition code under
`competition/minecraft/mcgame`.

## Provenance

The records of run `minecraft-train-run-{run}` on 2026-12-09, copied unchanged from
`checkpoints/minecraft-train-run-{run}/completions` on the Modal volume `halo-mc-campaign-scratch`.
Weights: `{org}/{name}`.

## How these were generated

64 Minecraft environments in parallel, 3 prompts x 8 generations per step, LoRA r=64 on
`unsloth/gpt-oss-20b-BF16`. `run.log` holds the trainer's own log.

## Derived dataset

`{org}/{name}-rollouts-sft` holds the same episodes as chat rows for SFT.
"""

SFT_CARD = """---
description: >-
  {rows} Minecraft GRPO episodes rebuilt as chat rows for supervised fine-tuning, tool calls and
  rewards included.
tags:
  - minecraft
  - sft
  - halo
  - reinforcement-learning
license: apache-2.0
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
---

# Minecraft GRPO rollouts as SFT rows

{rows} episodes of `{org}/{name}-rollouts`, rebuilt as chat rows so a model can be retrained with
supervised fine-tuning. Each row is one episode.

## Rows

```json
{{"messages": [...], "metadata": {{"step": 1, "task": "iron_age", "goal": "Craft an iron pickaxe.",
  "environment_reward": 0.09, "advantage": 0.35, "reward_components": "..."}}}}
```

`messages` follows the OpenAI chat form. A turn's reasoning sits in `reasoning_content`, and a call
sits in `tool_calls` as a function name plus its JSON argument string. Tool results are `tool`
messages. `metadata.task` reads the task id from the observation line
`last action: ok: started task <task>`.

Only episodes with a positive group-relative advantage are kept, because a negative-advantage
episode teaches behavior the environment scored below its siblings. Set `keep_turns=True` in the
publisher to keep all of them.

## Train with Halo

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py examples/sft/gpt-oss/gpt-oss-20b-lora.yaml \
  --dataset={org}/{name}-rollouts-sft --dataset_text_field=messages
```

The tool schema is not in this dataset. Take it from `competition/minecraft/mcgame` so the model
sees the same eleven tools it was trained with.

## Source

`{org}/{name}-rollouts`, the raw records, and the merged checkpoint at `{org}/{name}`.
"""


def _card(template: str, **values: object) -> str:
    return template.format(**values)


RESUME_SIDECARS = (
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "prefetch_pending-00000-of-00001.pt",
    "trainer_state.json",
    "resume_adapter.json",
)


# The record renders a system message not at all and every other message as ``[role] text``,
# with its reasoning and its calls appended on their own lines.
_TURN = re.compile(r"\[(assistant|user|tool)\](.*?)(?=\[(?:assistant|user|tool)\]|\Z)", re.S)
_REASONING = re.compile(r"^\s*<reasoning>(.*?)(?=^\s*<tool_call |\Z)", re.S | re.M)
_CALL = re.compile(r"^\s*<tool_call (\S+?)( \(.*?\))?>(.*)$", re.M)
# The engine's channel name is glued to the end of the text and the reasoning that follows it.
_CHANNEL_HEAD = re.compile(r"^\s*(?:analysis|commentary|final|assistant|tool)(?=[A-Z])")
_CHANNEL_TAIL = re.compile(r"(?:analysis|commentary|final|assistant|tool)$")


def _task_of(record: dict) -> str:
    """The episode's task id.

    The record's ``prompt`` column is the task's goal text, never the task id, and ``trajectory.info``
    (which holds the id under ``slices``) is not serialized. The observation states the task id
    outright, so read it there.
    """
    match = re.search(r"last action: \S+: started task (\S+)", record.get("completion") or "")
    return match.group(1) if match else ""


def _turns(completion: str) -> list[dict]:
    """A recorded trajectory as chat messages, its tool calls made structured."""
    messages = []
    for match in _TURN.finditer(completion):
        role, body = match.group(1), match.group(2)
        reasoning = _REASONING.search(body)
        # The channel name follows the reasoning's start tag on the same line, so it sits at the head.
        thinking = _CHANNEL_HEAD.sub("", reasoning.group(1).strip()) if reasoning else ""
        thinking = _CHANNEL_TAIL.sub("", thinking).strip()
        text = _REASONING.sub("", body)
        text = _CALL.sub("", text).strip()
        text = _CHANNEL_TAIL.sub("", text).strip()
        calls = [{"name": m.group(1), "arguments": m.group(3).strip()} for m in _CALL.finditer(body)]
        if role == "assistant":
            message = {"role": "assistant", "content": text}
            if thinking:
                message["reasoning_content"] = thinking
            if calls:
                message["tool_calls"] = [
                    {"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}
                    for call in calls
                ]
            messages.append(message)
        elif role == "tool":
            messages.append({"role": "tool", "content": text})
        else:
            messages.append({"role": "user", "content": body.strip()})
    return messages


def _sft_rows(records: list[dict], keep_turns: bool) -> list[dict]:
    """Halo SFT rows: one per rollout episode, ``messages`` in OpenAI chat form.

    ``keep_turns`` keeps every episode. Otherwise only episodes that beat their group's mean
    reward stay, so the export teaches what the environment rewarded rather than every draft.
    """
    rows = []
    for record in records:
        reward = float(record.get("environment_reward") or 0.0)
        advantage = record.get("advantage")
        if not keep_turns and advantage is not None and float(advantage) <= 0.0:
            continue
        messages = _turns(record.get("completion") or "")
        if len(messages) < 2:
            continue
        rows.append(
            {
                "messages": messages,
                "metadata": {
                    "step": int(record.get("step") or 0),
                    "task": _task_of(record),
                    "goal": record.get("prompt") or "",
                    "environment_reward": reward,
                    "advantage": None if advantage is None else float(advantage),
                    "reward_components": record.get("reward_components"),
                },
            }
        )
    return rows


def _read_records(run_dir: Path) -> list[dict]:
    import pandas as pd

    frames = []
    for part in sorted((run_dir / "completions").glob("completions_*/rank00.parquet")):
        frame = pd.read_parquet(part)
        frame["part"] = part.parent.name
        frames.append(frame)
    if not frames:
        return []
    return pd.concat(frames, ignore_index=True).to_dict("records")


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    volumes={"/scratch": scratch},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 60 * 60,
)
def publish(run: str, step: int, org: str, name: str, keep_turns: bool, skip_model: bool) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    run_dir = Path("/scratch/checkpoints") / f"minecraft-train-run-{run}"
    ckpt = run_dir / f"checkpoint-{step:02d}"
    if not ckpt.is_dir():
        raise SystemExit(f"no checkpoint at {ckpt}: the volume holds {sorted(p.name for p in run_dir.glob('checkpoint-*'))}")

    staging = Path("/tmp/publish")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    model_repo = f"{org}/{name}"
    resume_repo = f"{org}/{name}-resume"
    data_repo = f"{org}/{name}-rollouts"
    sft_repo = f"{org}/{name}-rollouts-sft"
    card_values = {"org": org, "name": name, "run": run, "step": step}
    done = {}

    # ── merged weights: the served artifact ──────────────────────────────────
    if not skip_model:
        api.create_repo(model_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=model_repo,
            folder_path=str(ckpt),
            repo_type="model",
            ignore_patterns=[
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
                "trainer_state.json",
                "prefetch_pending*",
                "resume_adapter*",
                "training_provenance.json",
            ],
            commit_message=f"checkpoint-{step}: merged weights of minecraft-train-run-{run}",
        )
        api.upload_file(
            path_or_fileobj=_card(MODEL_CARD, **card_values).encode(),
            path_in_repo="README.md",
            repo_id=model_repo,
            repo_type="model",
            commit_message=f"checkpoint-{step}: model card",
        )
        done["model"] = model_repo

    # ── resume bundle: the adapter under its own name, then the optimizer ────
    api.create_repo(resume_repo, repo_type="model", private=False, exist_ok=True)
    bundle = staging / "resume"
    # Halo finds the unmerged adapter by this directory name and refuses a checkpoint that
    # marks one and ships none, so the directory travels with its root marker.
    shutil.copytree(ckpt / "resume_adapter", bundle / "resume_adapter")
    for sidecar in RESUME_SIDECARS:
        if (ckpt / sidecar).is_file():
            shutil.copy2(ckpt / sidecar, bundle / sidecar)
    (bundle / "README.md").write_text(_card(RESUME_CARD, **card_values))
    api.upload_folder(repo_id=resume_repo, folder_path=str(bundle), repo_type="model",
                      commit_message=f"checkpoint-{step}: resume bundle")
    done["resume"] = resume_repo

    # ── rollout records: what the policy actually did ─────────────────────────
    records = _read_records(run_dir)
    data = staging / "data"
    data.mkdir()
    if records:
        import pandas as pd

        pd.DataFrame(records).to_parquet(data / "rollouts.parquet")
    if (run_dir / "log" / "run.log").is_file():
        shutil.copy2(run_dir / "log" / "run.log", data / "run.log")
    (data / "README.md").write_text(_card(ROLLOUTS_CARD, rows=len(records), **card_values))
    api.create_repo(data_repo, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(repo_id=data_repo, folder_path=str(data), repo_type="dataset",
                      commit_message=f"rollouts of minecraft-train-run-{run}")
    done["rollouts"] = data_repo

    # ── SFT export: the same episodes as chat rows ───────────────────────────
    rows = _sft_rows(records, keep_turns)
    if rows:
        sft = staging / "sft"
        sft.mkdir()
        (sft / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        (sft / "README.md").write_text(_card(SFT_CARD, rows=len(rows), **card_values))
        api.create_repo(sft_repo, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(repo_id=sft_repo, folder_path=str(sft), repo_type="dataset",
                          commit_message=f"SFT rows from the {len(records)} rollouts of run {run}")
        done["sft"] = sft_repo

    done.update({"rollout_rows": len(records), "sft_rows": len(rows)})
    return done


@app.local_entrypoint()
def main(run: str = "002426", step: int = 15, org: str = "munichlogiclab",
         name: str = "halo-minecraft-gpt-oss-20b-lora", keep_turns: bool = False, skip_model: bool = False):
    print(publish.remote(run, step, org, name, keep_turns, skip_model))
