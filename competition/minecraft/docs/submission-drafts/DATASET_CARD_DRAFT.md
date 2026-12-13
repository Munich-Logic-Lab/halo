---
# PRIVATE DRAFT — DO NOT PUBLISH WITHOUT EXPLICIT PARTICIPANT APPROVAL
tags:
  - white-circle-halo-competition
  - ft-gpt-oss
  - minecraft
  - tool-use
license: apache-2.0
---

# Halo Minecraft Verified SFT v5-4x Dataset (`mc-sft-verified-mix-v5-4x`) — Dataset Card Draft

Built for the **White Circle Halo Competition** (`ft-gpt-oss` track).

## Dataset Summary

`mc-sft-verified-mix-v5-4x` is a clean, strictly audited SFT dataset built reproducibly by `competition/minecraft/halo_env/build_verified_mix_v5.py --portal-weight 4` with **zero templated synthetic trajectories** and **uniform 15-tool `TOOL_SCHEMAS`** across every row.

| Split | Gameplay Rows (Real Paper) | Audited QA Rows | Live-Paper Verified Portal Rows | Templated Synthetic Rows | Total Rows |
|---|---:|---:|---:|---:|---:|
| `train.jsonl` | 2,204 | 715 | 1,088 (`272` unique × `4` exact exposures) | **0** | **4,007** |
| `test.jsonl` | 0 | 20 | 34 (`2` held-out seeds `500044, 500045`) | **0** | **54** |

- **SHA-256 checksums (`mix_v5_4x_stats.json`):**
  - `train.jsonl`: `05840780fb7ac19c92c2e23f076d9e23c517ee3e2a22dc8d987a2333f824bf65`
  - `test.jsonl`: `c410e55d58fa1598ce6c3e4d21b352d69fd152f07953db674c3e577e7bf9da35`
- **Multiplicity verification:** Every unique training portal row (`16` episodes × `17` turns = `272` rows) appears exactly `4` times in `train.jsonl` (no deduplication cancels weighting).

## Data Sources & Provenance

1. **Real Paper 1.21.4 Gameplay (`2,204` rows):** Successful survival gameplay trajectories (`wood_age`, `stone_age`, `smelting`, `iron_age`) collected on real Paper 1.21.4 + Mineflayer servers on training-only seeds (`< 1,000,000`).
2. **Audited Minecraft Survival QA (`715` train / `20` val):** Filtered factual survival QA derived from:
   - `Delta-Vector/Hydrus-Minecraft-QA`
   - `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`
   Audited against both `mc-qa-100.json` and the frozen `mc-qa-heldout-50.json` (`0` exact matches, `0` near-duplicates at Jaccard `>= 0.45`).
3. **Live-Paper Verified `portal_frame_drill` Demonstrations (`18` episodes = `306` unique rows; `16` train / `2` val):**
   - Collected on live Paper 1.21.4 + Mineflayer via `competition/minecraft/halo_env/collect_verified_portal_demos.py` across `14` distinct biomes on training-only spawns (`500001..500045`).
   - Every episode verified clean start (`obj=0.0`), cobblestone pedestal placement + `scan(block="cobblestone")`, hollow single-plane 4×5 obsidian frame, flint-and-steel ignition, and real Nether dimension transition (`entered:nether=1, obj=1.0`).
   - **Documented limitation:** All 18 collected portal demos align along the Z axis (Mineflayer `place()` consistently chose `spawnX+1` for the cobblestone pedestal).

## Strict Eval Isolation

- **Training gameplay seeds:** `< 1,000,000`
- **Training/val portal demo seeds:** `500001..500045` (strictly disjoint train/val `(task, seed)` split; `500044..500045` val only)
- **Controlled 4-task eval spawns:** `1000000..1000005` (zero overlap)
- **Dev `portal_frame_drill` spawns:** `2000001..2000006` (zero overlap)
- **Frozen final `portal_frame_drill` test spawns:** `3000000..3000005` (zero overlap; never used for training or tuning)
