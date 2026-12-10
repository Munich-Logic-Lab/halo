# Warm start, the fixed game and GRPO on B200

Read this before launching the next Halo run on the Minecraft environment. It covers a game fix that changes every
result, the SFT warm start built for GRPO, what changed in the environment and the Modal runner, and how to launch a
run on B200s. Every number comes from a run or a count named beside it.

## An air soft-lock ended most failed episodes

Until commit `9563693a` the sidecar interrupted any action while the player's air was below 10 of 20, including an
action that started below 10. The world is frozen between actions, so the next action, a swim to the surface
included, was cut off at its first air update, about a tick in. Air stayed where it was, and the player usually
drowned and respawned with an empty inventory. That is why so many episodes stalled right after the stone pickaxe.

Counting an episode as trapped when it has 5 or more air interrupts in a row, over unsolved smelting and iron_age
episodes:

| Run | Unsolved | Trapped |
|---|---|---|
| Served base, two runs on test seeds | 15 | 13 |
| Served SFT v1, test seeds | 19 | 17, all drowned |
| SFT v1 collection, train seeds | 213 | 176 |

Since the fix, air interrupts once, when it falls below 10 during an action, as a mob interrupts only when it comes newly
close. The live test `test_an_action_that_starts_short_of_air_runs` floods the player over RCON, takes the
interrupt and walks out. On Paper 1.21.4 it passes with the fix and fails on the old rule with
`interrupted: running out of air, air 9/20`.

This changes the game the eval plays. Results from before `9563693a` (base 76/96, SFT v1 77/95, the parity
baseline's 62/96) do not compare with results after it.

## Results on the fixed game

Served with Halo's patched vLLM on one H100, as the GRPO runner serves, on test seeds 1000000-1000007 with 3
repeats, `--keep-last-observations 3 --history-turns 0`:

| Task | Base | SFT v2 |
|---|---|---|
| wood_age | 24/24 | 24/24 |
| stone_age | 23/24 | 24/24 |
| smelting | 20/24 | 22/24 |
| iron_age | 21/24 | 21/22 |
| Solved | 88/96 | 91/94 |
| Mean objective | 0.967 | 0.989 |
| Mean turns | 43.9 | 33.6 |

SFT v2 lost two iron_age episodes to sidecar faults, which the eval counts as failed episodes, not as unsolved
ones. It solves iron_age in 51 turns on average against the base model's 73. The four eval tasks are now close to
their ceiling, so the harder tasks are where further training shows.

On `into_the_nether` (same seeds, 3 repeats, 60 game minutes and 300 turns) neither model enters the Nether, and
SFT v2 is no better than the base model:

| into_the_nether | Base | SFT v2 |
|---|---|---|
| Solved | 0/24 | 0/23 |
| Mean objective | 0.42 | 0.43 |
| Furthest milestone iron ingots | 16 | 16 |
| Reached the iron pickaxe | 0 | 1 |
| Deaths per episode | 3.7 | 5.7 |
| Mean turns | 276 | 285 |

The furthest milestone is read off each episode's objective, assuming the milestones came in order. Two thirds
of the episodes smelt iron and then stop short of the iron pickaxe, which iron_age solves about nine times in ten;
why the portal task stalls there is not checked. SFT v2 lost one episode to a sidecar fault.

## Most smelting and iron turns never trained

Halo's environmental GRPO trains each assistant turn as its own row: the history the engine showed before the
turn, then the turn. The H200 runner drops any row over `max_train_row_tokens` (10,240, the most eager attention
fits). With the full history, a game reply of about 400 tokens per turn adds up fast. Counted over 3,296 logged
turns under the harmony template and the o200k_harmony tokenizer:

| Task | Turns over 10,240, full history | Over 10,240, last 3 replies whole |
|---|---|---|
| wood_age | 5% | 0% |
| stone_age | 31% | 1% |
| smelting | 40% | 0% |
| iron_age | 57% | 0% |

The dropped turns are the late ones, where the furnace and the iron happen. The environment now takes
`keep_last_observations`: the latest replies stay whole and older ones shrink to their `last action:` line. It is
3 in `halo_env/configs/gptoss-20b-minecraft-lora.yaml`. The cut runs through Halo's `observation_view`, so the
engine and the trainer's per-turn rows read the same text. The agent loop's `--keep-last-observations` shares the
code (`mcgame/history.py`), so evaluate a model trained this way with `--keep-last-observations 3`.

## The SFT warm start

`halo_env/build_sft_dataset.py` turns logged train-seed episodes into one row per kept turn, laid out exactly as
GRPO trains that turn. A turn is kept when the game ran it, it did not fail, it claimed no goal falsely, and it came
no later than the episode's last new milestone. A `wait` is never kept, and at most 3 `plan` or `drop` turns per
episode: those always succeed, and SFT v1, trained before this cap, stalled on them and lost iron_age episodes.
Test-seed logs are refused.

SFT v2 trained from the base model on two rounds of train-seed episodes, played before the air fix: 960 planned
for the base model through OpenRouter (into_the_nether included), and 400 planned for SFT v1 on our server, stopped
at 388. The builder read 1,439 episode logs, since an episode restarted after a fault logs again. That gave 19,017
rows, one epoch on 2 B200s in 57 minutes, train loss 0.78, held-out loss 0.598. The merged checkpoint is
`halo-mc-sft:/checkpoints/sft-v2/checkpoint-570`; GRPO loads it as its base through the runner's
`MODEL_VOLUME` and `BASE_MODEL` knobs.

`deploy/sft_row_check.py` renders a dataset row with Halo's `render_conversation` and fails unless the text equals
the row as written and only the last turn trains. `deploy/modal_eval.py --serve <model>` plays the eval against our
own vLLM server; on that server the base model never quit an episode, while through OpenRouter it often stopped
after three replies without a call.

## Other environment changes

- `solve_speed_bonus: 0.2` adds up to 0.2 to the reward of a solve, more the fewer of `max_turns` it used. It is
  training only; the eval scores the objective.
- The drills `smelting_drill` and `iron_drill` carry the goal text of `smelting` and `iron_age` and start with a
  stone pickaxe, a furnace and coal (`iron_drill` adds a crafting table and two sticks). The kit is held, not
  obtained, and the milestones are only the stages the kit leaves. No eval task has a kit. Through OpenRouter,
  `smelting_drill` solved 2 of 2 in 3 turns on average, too easy to teach much; `iron_drill` solved 1 of 2.
- `TRAIN_WEIGHTS` and `TRAIN_ROWS` set the share of each task in the GRPO dataset.

## GRPO on B200s

The Modal runner (`deploy/modal_train.py`, `deploy/hf_smoke.sh`) keeps the H200 eager run as it was when none of
these are set:

| Knob | What it does |
|---|---|
| `GPU=B200:2` | the card; one serves vLLM, one trains |
| `TRAIN_ATTN=fa4` | installs the halo:blackwell image's FA4 wheel and cutlass-dsl pins into the trainer environment (without their dependencies, which would replace the locked torch) |
| `TRAIN_OVERRIDES` | more trainer flags; each replaces the mode's flag of the same key |
| `SIDECARS=32` | splits the worlds over 32 sidecar processes, each restarted if it dies |
| `START_CONCURRENCY` | episode starts the game service runs at once (default 4) |
| `MODAL_SECRETS=` | launches without the HF and W&B secrets |
| `MODEL_VOLUME=halo-mc-sft` | mounts that volume at /models, so `BASE_MODEL` can name a checkpoint on it |

Rollouts set the pace of a step. A 3-step test from SFT v1 (64 worlds, 32 episodes per step,
`packed_microbatch_tokens=65536`, `log_phase_times=true`) timed its first step at 1,199 s waiting for rollouts,
against 112 s for the no-grad pass, 97 s for the loss forward and 226 s for the backward. On the fixed game the
episodes play longer: a run from SFT v2 averaged 56 turns at about 12 s each, and its first round took 1,980 s.

Three things lost episodes or the run on the way, each fixed in the runner:

- One sidecar is one Node process and runs all its bots on one thread. At 64 worlds it sat at 96-98% of a core
  while the 64-core container was 97% idle, and 14 of 32 episodes died on action requests that timed out.
  `SIDECARS=N` splits world i to sidecar i % N.
- Split sidecars then started a round's 32 episodes at once, and more than half timed out waiting for their
  start chunks, while one Paper server ran at 15 cores generating terrain. The single sidecar had staggered the
  starts by accident; `START_CONCURRENCY` now does it on purpose, and the next round lost 3 of 32.
- A two-world sidecar ran out of a 1 GB heap and died, and a dead sidecar holds the fewest live episodes, so the
  service kept sending new ones to it. Each sidecar now restarts in a loop with at least 4 GB of heap.

The run from SFT v2 (`--max_turns=100`, `learning_rate=1e-5`) finished one step with 9% invalid episodes, a 60%
solve rate and no degenerate groups, then ran out of GPU memory in its second step: 47% of that round's episodes
ran to the 100-turn cap, and `packed_microbatch_tokens` packs a round into one bin per accumulation slot, so a
bin holds about one long episode (it asked for 9.28 GiB more with 167 GiB in use). No checkpoint was saved.

For the next run I would leave out `packed_microbatch_tokens` (FA4 trains row by row, and training is not what
bounds the step), keep the turn cap at the config's 160 so iron_age episodes are not cut off half the time, and set
`--save_steps` low enough that a crash costs at most a few steps:

```bash
GPU=B200:2 TRAIN_ATTN=fa4 MODAL_SECRETS= MODEL_VOLUME=halo-mc-sft \
BASE_MODEL=/models/checkpoints/sft-v2/checkpoint-570 SIDECARS=32 MAX_TRAIN_ROW_TOKENS=16384 \
TRAIN_WEIGHTS="stone_age=0.1 smelting=0.35 iron_age=0.45 iron_drill=0.1" TRAIN_ROWS=2000 TRAIN_MAX_STEPS=<steps> \
TRAIN_OVERRIDES="--log_phase_times=true --gradient_accumulation_steps=32 --save_steps=4 --learning_rate=1e-5 --warmup_steps=1" \
modal run --detach competition/minecraft/deploy/modal_train.py --mode train
```

That command has not been run as written. A step costs about $9 on Modal at about 30 minutes.

## The game as of 2026-12-10, and the runbook for a fresh workspace

Two more game changes followed the air fix, so the eval needs a new baseline before anything is compared:

- The player is paused between actions (`3dcf3b6a`): no movement, no damage, no regeneration while the model thinks.
  In six into_the_nether episodes 10 of 24 deaths came between actions. A paused player's air refills, about 2 s to
  full, so every action starts with fresh air; no Minecraft command holds a player's air.
- GRPO charges deaths, damage and turns short of air, and ends a rollout at its first death (`c0f4fa89`, the
  environment's `death_penalty`, `damage_penalty`, `low_air_penalty`, `end_on_death`). The eval scores the objective
  alone.

In a Modal workspace that has neither the SFT checkpoint nor its volume, from the repository root:

```bash
# SFT v2 from its 1.76 GB adapter (a checkpoint's resume_adapter folder), merged into the hub base on Modal CPU
modal run competition/minecraft/deploy/modal_sft.py --merge-adapter <adapter folder> --run sft-v2-merged
# the new baseline: base and SFT v2, 96 test episodes each, plus the harder task
cd competition/minecraft
modal run deploy/modal_eval.py --run served-base-v3 --seeds 8 --repeats 3 --shards 24 --no-record \
  --history-turns 0 --keep-last-observations 3 --serve unsloth/gpt-oss-20b-BF16
modal run deploy/modal_eval.py --run served-sft-v2-v3 --seeds 8 --repeats 3 --shards 24 --no-record \
  --history-turns 0 --keep-last-observations 3 --serve /models/checkpoints/sft-v2-merged
# add --tasks into_the_nether to either for the harder eval
```

The GRPO launch from SFT v2 is the command under GRPO on B200s above, with
`BASE_MODEL=/models/checkpoints/sft-v2-merged`, `into_the_nether=0.15` in `TRAIN_WEIGHTS` so rollouts reach the stage
where players die, and `TRAIN_MAX_STEPS` set from the workspace's credit at about $9 a step. None of these commands
has run on the paused game yet.

## Things that look wrong but are not

- On our vLLM server, 1,790 of 1,843 base-model turns came back with reasoning that starts with `analysis` and ends
  with `assistant`: the reasoning parser decodes the harmony markers around the analysis as words. GRPO trains on
  token ids, so it is unaffected; `build_sft_dataset.py` strips the two words from served logs.
- 153 of 2,805 served turns carried no parsed call, 26 of them with the call written as text in the native harmony
  layout. The `gpt_oss_text` parser on the GRPO server is the same, so the run sees these turns as calls left out.
- A round still loses a few episodes to `Timeout waiting for N chunks to load` at their start; Halo marks them
  invalid and the run goes on. More than half of a round three rounds in a row halts the run.
