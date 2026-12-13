# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: modal
- Team lead: @PanchoK50
- Branch of the public fork that holds the final code: pancho/minecraft-knowledge-sft (private draft; not yet pushed to public fork)

## What changed and why

We built a live Paper 1.21.4 + Mineflayer 15-tool Minecraft environment integrated with Halo's BF16 LoRA SFT and asynchronous GRPO trainers, and post-trained `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16` → `sft-v2-merged` → `sft-verified-v5-4x/checkpoint-246`, 1 epoch, `seed=42`, `lr=2e-5`) on `4,007` clean SFT rows (`2,204` real Paper gameplay rows + `715` audited survival QA rows + `4×`-weighted `272` live-Paper verified `portal_frame_drill` rows from `16` training spawns, `0` templated synthetic rows; `54` strictly disjoint validation rows).

## Result

Measured on Modal (1× H100 vLLM in `modal_eval.py` + Paper 1.21.4 CPU shards, `--history-turns 0 --keep-last-observations 3`, fixed `level-seed=halo`, unaided; SFT training in `modal_sft.py` and frozen 50-QA rubric in `modal_eval_qa_100.py` ran on 1× B200):

- **Frozen final `portal_frame_drill` (`3000000..3000005` × 2, provided kit `{obsidian: 12, cobblestone: 16, flint_and_steel: 1}`, no from-scratch claim):**
  - **Matched `n=11` first-completed pairs** (`Base` `3000003:r1` failed `[Errno 104]`): solve rate `0.0%` → `18.2%`, mean objective `0.0284` → `0.2557`, mean game turns `58.45` → `49.91`, invalid actions `84` → `35`.
  - **All `n=12` `sft-verified-v5-4x` attempts (reported separately):** solve rate `16.7%`, mean objective `0.2396`.
- **Greedy confirmation `portal_frame_drill` (`4000000..4000005`, `temp=0.0`, separate from `3000000..3000005`):**
  - **Matched `n=4`** (`4000001` & `4000003` interrupted on Base at budget limit and excluded from both sides): `0.0%` (`0/4`) → `50.0%` (`2/4`).
  - **All `n=6` `sft-verified-v5-4x` attempts:** `50.0%` (`3/6`, all 3 misses hit Turn-12 overhanging leaves).
- **Controlled 4-task suite (`wood_age`, `stone_age`, `smelting`, `iron_age`, spawns `1000000..1000005` × 2, `n=48`):**
  - Overall solve rate: `93.8%` → `93.8%` (both returned `episodes.json` and strict first-completed traces).
  - 43 common wins total game turns: **strict first-completed** `1,470` → `1,260` (matching project page); **returned `episodes.json` (incl. auto-retries)** `1,474` → `1,261`.
  - Invalid tool calls (`n=48`): **strict first-completed** `97` → `27` (matching project page); **returned `episodes.json`** `99` → `27`.
  - Deaths (`n=48`): `1` → `4`.
- **Frozen held-out 50-QA rubric score:** `62.0%` → `60.0%`.

## How to reproduce

```bash
# Zero-GPU audit of committed controlled-eval, frozen 50-QA, and final portal artifacts
bash competition/minecraft/deploy/reproduce_eval.sh --verify-local --python-bin python3.12

# Frozen final portal_frame_drill suite on one node, no account or token (all 12 keys: 3000000..3000005 x 2,
# temp=1.0, ~20 min/model): Halo's public vLLM image serves the model on GPU 0, Paper 1.21.4 shards play beside it
bash competition/minecraft/deploy/reproduce_eval.sh --backend local \
  --suite portal --model "unsloth/gpt-oss-20b-BF16" --run-name eval-base --out-dir /tmp/halo-mc-reproduce

# Trained checkpoint (its public HF repo ID once published, or a local path under HALO_SCRATCH; --suite gameplay
# runs the 4-task suite; --backend modal runs either on Modal, and is the only backend for --suite qa50)
bash competition/minecraft/deploy/reproduce_eval.sh --backend local \
  --suite portal --model "<checkpoint>" --run-name eval-v5-4x --out-dir /tmp/halo-mc-reproduce
```

The local backend needs Docker with GPU access, one GPU with 48 GB or more, about 3 GB of RAM per shard (6 for the
portal suite, 12 for the 4-task suite) and 60 GB of disk for the model.

## What it builds on

- Mineflayer, MIT, https://github.com/PrismarineJS/mineflayer
- mineflayer-pathfinder, MIT, https://github.com/PrismarineJS/mineflayer-pathfinder
- mineflayer-collectblock, MIT, https://github.com/PrismarineJS/mineflayer-collectblock
- mineflayer-pvp, MIT, https://github.com/PrismarineJS/mineflayer-pvp
- mineflayer-tool, MIT, https://github.com/PrismarineJS/mineflayer-tool
- Paper 1.21.4, https://papermc.io (run with `itzg/minecraft-server`)
- `Delta-Vector/Hydrus-Minecraft-QA`, https://huggingface.co/datasets/Delta-Vector/Hydrus-Minecraft-QA
- `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`, https://huggingface.co/datasets/Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset

## Limits & Remaining Blockers

- **Provided kit & no from-scratch Nether claim:** `portal_frame_drill` provides `{obsidian: 12, cobblestone: 16, flint_and_steel: 1}` to isolate portal construction, ignition, and entry; `sft-verified-v5-4x` is **untested** on from-scratch `into_the_nether` (the earlier `0/8` result was on older `sft-knowledge-v3`). The `n=11` matched portal subset applies only to our recorded comparison; `--suite portal` runs all 12 keys. All 18 verified portal demos align along the Z axis.
- **Same-world & retry caveats:** Paper `level-seed` is fixed at `halo` (spawns test unseen locations, not independent world seeds). Both 4-task runs experienced automatic Modal shard retries (on 4-task invalid actions, returned `episodes.json` is `99` vs `27` while strict first-completed traces are `97` vs `27`; see `BASELINE_PARITY_AUDIT.md`). Frozen 50-QA dipped `62.0%` → `60.0%` and 4-task deaths rose `1` → `4`.
- **Open submission blockers (private draft, `final_review: false`):** Public HF checkpoint/dataset, public writeup, and X post are not yet published; the portal and 4-task suites rerun on one node with no token (`--backend local`), but take about 20 and 55 min per model, past a 30-min rerun budget, and run `repeats=2`; the 50-QA suite runs on Modal only.

## Acknowledgment

- Rules read and accepted by: @oreoleo4103, 2026-12-04
- Rules read and accepted by: @PanchoK50, 2026-12-05
- Rules read and accepted by: @chrissiwaffler, 2026-12-06
