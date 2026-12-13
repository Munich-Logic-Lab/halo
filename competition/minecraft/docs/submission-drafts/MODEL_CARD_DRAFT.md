---
# PRIVATE DRAFT — DO NOT PUBLISH WITHOUT EXPLICIT PARTICIPANT APPROVAL
base_model: unsloth/gpt-oss-20b-BF16
tags:
  - white-circle-halo-competition
  - ft-gpt-oss
  - minecraft
  - tool-use
  - sft
license: apache-2.0
---

# GPT-OSS-20B Minecraft Agent (`sft-verified-v5-4x/checkpoint-246`) — Model Card Draft

Built for the **White Circle Halo Competition** (`ft-gpt-oss` track, partner track: `modal`).

## Model Summary & Exact Training Lineage

- **Base Model:** `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`, 20B MoE, 32 experts, top-4 routing)
- **Stage 1 (Gameplay Warm-Start):** `sft-v2-merged` — BF16 LoRA SFT (merged) on real Paper 1.21.4 + Mineflayer survival gameplay trajectories (`wood_age`, `stone_age`, `smelting`, `iron_age`).
- **Stage 2 (Clean Verified Portal + Gameplay + QA SFT):** `sft-verified-v5-4x/checkpoint-246` — 1-epoch Halo BF16 LoRA SFT (merged + `resume_adapter`) on `4,007` rows (`2,204` real gameplay + `715` audited survival QA + `4×`-weighted `272` live-Paper verified `portal_frame_drill` rows from `16` training spawns; `0` templated synthetic rows; `54` strictly disjoint validation rows).
  - Hyperparameters: `seed=42`, `learning_rate=2e-5`, `num_train_epochs=1`, `246` steps on 1× B200 (Modal, `train_loss=0.7354`, `eval_mean_token_accuracy=0.8781`).
  - Training recipe: `competition/minecraft/halo_env/configs/gptoss-20b-minecraft-sft-warmstart.yaml`.
  - Dataset builder: `competition/minecraft/halo_env/build_verified_mix_v5.py --portal-weight 4`.

## Verified Evaluation Results (All Private Modal Runs, `--history-turns 0 --keep-last-observations 3`)

### 1. Frozen Final `portal_frame_drill` (`3000000..3000005` × 2, Provided Kit, Unaided)
- **Starting kit (`tasks.py:173`):** `{"obsidian": 12, "cobblestone": 16, "flint_and_steel": 1}` (60-turn cap). Isolates 4×5 portal frame construction, ignition, and Nether entry — **not** a from-scratch Nether run.
- **Matched `n=11` first-completed pairs** (`Base` `3000003:r1` failed `[Errno 104]` and was stopped during retry; `Base` `3000003:r0` first-completed `obj=0.0` used strictly):
  - Solve rate (`root_reached` + verified Paper `in nether` obs): `0/11 (0.0%)` (Base) → **`2/11 (18.2%)`** (`sft-verified-v5-4x`)
  - Mean objective: `0.0284` → **`0.2557`** (`4/11` episodes `> 0.0625` vs `0/11` Base)
  - Mean game turns: `58.45` → **`49.91`** (max `60`)
  - Invalid tool calls (`score.invalid_actions`): `84` → **`35`**
- **All `n=12` `sft-verified-v5-4x` attempts (reported separately):** `2/12 (16.7%)` solved, mean objective `0.2396`, mean game turns `50.75`, `40` invalid actions, `0` infra errors.

### 2. Controlled 4-Task 48-Episode Suite (`1000000..1000005` × 2)
- Overall solve rate: `45/48 (93.8%)` (Base) → **`45/48 (93.8%)`** (`sft-verified-v5-4x`, zero overall regression; `wood_age 12/12`, `stone_age 12/12`, `smelting 11/12`, `iron_age 10/12`).
- Efficiency on 43 common wins: `1,474` → **`1,261` game turns (`-14.5%`, faster on `29/43`)** (`1,470` → `1,260`, `-14.3%` on strict first-completed traces).
- Invalid tool calls: `99/1789 (5.53%)` → **`27/1647 (1.64%)`** (`3.7×` reduction on returned `episodes.json`; strict first-completed traces: `97` → `27`).
- Deaths: `1` (Base) → `4` (`sft-verified-v5-4x`).

### 3. Frozen Paraphrase-Audited 50-QA Rubric (`do_sample=False`, `reasoning_effort=low`)
- `Base BF16`: `31/50 (62.0%)`
- `sft-verified-v5-4x/checkpoint-246`: **`30/50 (60.0%)`** (`-1` vs Base; prior `grpo-v4-step6` scored `34/50 (68.0%)` but regressed on 4-task overall `43/48`).

## Limitations & Risks

- **No from-scratch Nether claim:** `sft-verified-v5-4x` is **untested** on from-scratch `into_the_nether` (the earlier `0/8` result was on older `sft-knowledge-v3`); `portal_frame_drill` provides obsidian, cobblestone, and flint and steel.
- **Axis limitation:** All 18 verified live-Paper portal demonstrations align along the Z axis.
- **Same-world evaluation:** Paper `server.properties` fixes `level-seed=halo`; test seeds evaluate unseen spawn coordinates/biomes rather than independent map seeds.
- **Retry disclosure:** Both 4-task runs experienced automatic Modal shard retries on connection errors (`BASELINE_PARITY_AUDIT.md`).
