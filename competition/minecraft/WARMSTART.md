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
TRAIN_OVERRIDES="--log_phase_times=true --gradient_accumulation_steps=32 --save_steps=4 --learning_rate=1e-5 --warmup_steps=0" \
modal run --detach competition/minecraft/deploy/modal_train.py --mode train
```

That command has not been run as written. A step costs about $9 on Modal at about 30 minutes. Keep
`--warmup_steps=0`: every Transformers schedule with warmup starts at a learning rate of 0, so with any warmup the
first step, about an hour here, changes no weight.

## The game as of 2026-12-10, and the runbook for a fresh workspace

Four more game changes followed the air fix, so results from before them do not compare with results after them:

- The player is paused between actions (`3dcf3b6a`): no movement, no damage, no regeneration while the model thinks.
  In six into_the_nether episodes 10 of 24 deaths came between actions. A paused player's air refills, about 2 s to
  full, so every action starts with fresh air; no Minecraft command holds a player's air.
- Paper kicks a player who hangs in the air for a few seconds as flying, and a paused player hung in the air for the
  whole of the model's turn: 3 of 15 eval episodes ended with the kick. The servers allow flight since `9a85763a`.
- GRPO charges deaths, damage and turns short of air, and ends a rollout at its first death (`c0f4fa89`, the
  environment's `death_penalty`, `damage_penalty`, `low_air_penalty`, `end_on_death`). The eval scores the objective
  alone.
- `use` with a `target` looks for a block of that name before an entity, as `goto` does (`0ea825ee`). Before it,
  `use(bucket, target=water)` looked only for an entity called water and failed with `no water within 48 blocks`,
  even beside a lake. The into_the_nether eval logs of 2026-12-10 hold 1,031 bucket calls with a block name as
  target, and none worked; the same bucket given x, y, z worked 107 times. On a local Paper server,
  `use(water_bucket, target=lava)` now turns lava sources into obsidian, 3 of 6 in a test pool.

The four-task results ran on the paused game before `0ea825ee`, with the protocol of the results above (runs
`served-base-v4`, `served-sft-v2-v4` and `served-grpo-step2-v4`):

| Task | Base | SFT v2 | GRPO step 2 |
|---|---|---|---|
| wood_age | 24/24 | 24/24 | 23/24 |
| stone_age | 23/23 | 23/24 | 23/24 |
| smelting | 21/24 | 24/24 | 21/24 |
| iron_age | 20/22 | 19/23 | 22/24 |
| Solved | 88/93 | 90/95 | 89/96 |
| Mean objective | 0.981 | 0.976 | 0.974 |
| Mean turns | 40.6 | 32.4 | 34.9 |

As on the air-fixed game, the base model and SFT v2 solve the same share within a few episodes, and SFT v2 takes a
fifth fewer turns, 32.4 against 40.6. GRPO step 2, one update from SFT v2 (GRPO from SFT v2 on the paused game, below), lands within
the same few episodes. The base model lost 3 episodes to game-side faults, SFT v2 lost 1 and GRPO none; the eval
counts them as failed, not as unsolved.

The base model never enters the Nether on any version of the game. Runs `served-base-nether-original` (the game at
`6b2148b2`, before the air fix), `served-base-nether-airfix`, `served-base-nether-v4` and `served-base-nether-v5`
(at `0ea825ee`):

| into_the_nether, base model | Before the air fix | Air fix | Paused game | Bucket fix |
|---|---|---|---|---|
| Solved | 0/23 | 0/24 | 0/23 | 0/18 |
| Mean objective | 0.38 | 0.42 | 0.40 | 0.38 |
| Iron ingots or further | 11 | 16 | 13 | 10 |
| Reached the iron pickaxe | 1 | 0 | 0 | 0 |
| Deaths per episode | 1.4 | 3.7 | 3.6 | 3.3 |
| Mean turns | 252 | 276 | 293 | 291 |

The air fix gets more episodes to iron; pausing the player does not lower the deaths here, because they come during
actions. Of the 81 deaths in the paused game's logs, 61 were to mobs (34 zombies, 13 skeletons, 12 creepers, 2
drowned) and 15 to lava. A death respawns the player with an empty inventory, so an episode that loses its pickaxe
spends turns mining iron ore without one. The only base episode with an iron pickaxe ran before the air fix, and the
old air rule cut off 79 of its 300 actions. No episode on any version held obsidian, and the bucket calls that
obsidian needs failed until `0ea825ee`. Each run's steps logs are on the `halo-mc-eval` volume under its name, and
`agent/report.py` renders them turn by turn.

With the bucket fix the calls work in play: 9 of the 24 episodes filled a water bucket and 4 a lava bucket.
None held obsidian, which an iron pickaxe cannot mine, and none cast a portal frame in place. That run lost 6 of 24
episodes, 5 to the sidecar's 4 GB V8 heap running out and 1 to a 600 s timeout; the paused-game run lost 1.

The crashes came from mineflayer-tool, not from the bucket fix. mineflayer-collectblock asks mineflayer-tool's
`equipForBlock` for a tool with `getFromChest` set, and when the bot holds nothing that can harvest the block, that
function fetches from no chest and calls itself again, without end. A stone pickaxe that breaks on the way to an
ore leaves the bot in exactly that state, after a long dig. With the sidecar logging each action and its heap
(`e96c9824`), a rerun of the crash-prone seeds caught two crashes, both inside `mine(iron_ore)`. A replay of one
in the eval image reached 9.8 GB, its heap snapshot held about a million pending async calls, and a pickaxe with
two uses left, dug down to an ore, reproduces it locally (4.37 GB, then the sidecar dies). Since `4cc218e0`
`equipForBlock` runs with `getFromChest` off and the mine fails at once with the ore's tool requirement. The five
crashes of the bucket-fixed run predate the action log, so that they hit the same loop is likely but not checked.
A timed-out action also kept looping into the next one until `66ee4384`.

In a Modal workspace that has neither the SFT checkpoint nor its volume, from the repository root:

```bash
# SFT v2 from its 1.76 GB adapter (a checkpoint's resume_adapter folder), merged into the hub base on Modal CPU
modal run competition/minecraft/deploy/modal_sft.py --merge-adapter <adapter folder> --run sft-v2-merged
# the baseline: base and SFT v2, 96 test episodes each, plus the harder task
cd competition/minecraft
modal run deploy/modal_eval.py --run served-base-v4 --seeds 8 --repeats 3 --shards 24 --no-record \
  --history-turns 0 --keep-last-observations 3 --serve unsloth/gpt-oss-20b-BF16
modal run deploy/modal_eval.py --run served-sft-v2-v4 --seeds 8 --repeats 3 --shards 24 --no-record \
  --history-turns 0 --keep-last-observations 3 --serve /models/checkpoints/sft-v2-merged
# add --tasks into_the_nether to either for the harder eval
```

The GRPO launch from SFT v2 is the command under GRPO on B200s above, with
`BASE_MODEL=/models/checkpoints/sft-v2-merged`, `into_the_nether=0.15` in `TRAIN_WEIGHTS` so rollouts reach the stage
where players die, and `TRAIN_MAX_STEPS` set from the workspace's credit.

## GRPO from SFT v2 on the paused game

One run from SFT v2 went two steps on 2 H200s with eager attention, in the teammate workspace `francisco-kusch`:
`BASE_MODEL=/models/checkpoints/sft-v2-merged`, `SIDECARS=32`,
`TRAIN_WEIGHTS="smelting=0.3 iron_age=0.4 iron_drill=0.1 into_the_nether=0.2"`, 32 episodes a step,
`--max_turns=120`, a learning rate of 3e-5 held constant after `--warmup_steps=1`, and
`--merge_expert_lora_on_save=false`, so a checkpoint holds the adapter alone.

| Step | Wall time | Waiting for rollouts | No-grad pass | Forward and backward | Reward | Solve rate |
|---|---|---|---|---|---|---|
| 1 | 84 min | 1,043 s | 1,011 s | 1,981 s | 0.53 | 56% |
| 2 | 56 min | 0 s | 850 s | 1,674 s | 0.49 | 50% |

Step 1 trained at a learning rate of 0, the warmup trap under the B200 command, so step 2 is the run's only update.
Its rollouts were played during step 1 by the same weights, and step 1's wall time includes about 16 minutes of
trainer start. No episode in either round was invalid. Checkpoint-2 merged into SFT v2 on Modal CPU in 3 minutes
(`deploy/modal_sft.py --merge-path`) as `halo-mc-sft:/checkpoints/grpo-v1-step2`, and its four-task eval is the GRPO
column above. The two steps cost $37.20; the run stopped there, since the next save was at step 4.

## The player's air came from any mob

mineflayer 4.39.0 sets `bot.oxygenLevel` from the `air_supply` metadata of every entity it hears about, with no
check that the entity is the bot. A mob losing air anywhere in sight, a cow swimming or a zombie in a lake, set the
player's air: the sidecar cut actions short as `running out of air` while the player stood on dry land, and the
observation showed the mob's air. Since `e1e368a3` the sidecar reads the player's air from metadata for its own
entity id.

The live test `test_a_mob_drowning_in_sight_leaves_the_players_air_alone` holds a NoAI cow under water behind glass
five blocks from a player on a dry platform. On the old sidecar a 12 s `wait` ended with `interrupted: running out of
air, air 9/20`; now it runs to the end with the player's air at 20.

Every result above ran with these false readings. In the nether logs on this machine, air interrupts are 11% to 34%
of all steps, and hundreds of them came with the nearest water 3 m or more from the player's feet, too far for the
player's eyes to be under water:

| into_the_nether run | Steps | Air interrupts | Nearest water 3 m or more away |
|---|---|---|---|
| `served-base-nether-original`, before the air fix | 6,441 | 2,165 | 2,101 |
| `served-base-nether-v4` | 7,596 | 1,214 | 194 |
| `served-sft-v2-nether-v4` | 5,316 | 773 | 244 |
| `served-base-nether-v5` | 6,594 | 707 | 246 |

In the run before the air fix nearly every air interrupt was a mob's air, so most of the soft-lock at the top of this
page came from this bug. How many of the interrupts beside water were the player's own is not checked.

## Things that look wrong but are not

- On our vLLM server, 1,790 of 1,843 base-model turns came back with reasoning that starts with `analysis` and ends
  with `assistant`: the reasoning parser decodes the harmony markers around the analysis as words. GRPO trains on
  token ids, so it is unaffected; `build_sft_dataset.py` strips the two words from served logs.
- 153 of 2,805 served turns carried no parsed call, 26 of them with the call written as text in the native harmony
  layout. The `gpt_oss_text` parser on the GRPO server is the same, so the run sees these turns as calls left out.
- A round still loses a few episodes to `Timeout waiting for N chunks to load` at their start; Halo marks them
  invalid and the run goes on. More than half of a round three rounds in a row halts the run.
- An eval log line `failed: [Errno 104] Connection reset by peer` comes from Modal preempting the shard's
  container. A `Container terminated due to preemption` line follows it, the shard plays all its episodes again, and
  the summary keeps only the replay. All 10 resets in the eval logs of 2026-12-10 came with a preemption.
