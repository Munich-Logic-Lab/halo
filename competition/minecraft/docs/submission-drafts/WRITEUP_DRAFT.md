# Post-Training GPT-OSS-20B for Real Interactive Minecraft 1.21.4 (Private Writeup Draft)

> **Status:** Private draft (`final_review: false`). No public uploads, posts, or pushes have been made.

## 1. Goal & Environment

We integrated a real, interactive **Paper 1.21.4 + Mineflayer** 15-tool Minecraft environment with Halo's BF16 LoRA SFT and asynchronous GRPO trainers to post-train `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`). Every evaluation runs against real Minecraft servers (`fresh_world=True`, `--history-turns 0 --keep-last-observations 3`, 15-tool `TOOL_SCHEMAS`, unaided vLLM inference).

## 2. Key Scientific Finding: Verified Live Demonstrations & Mix Weighting Matter More Than Unverified Synthetic Data

Our earlier pipeline (`sft-knowledge-v4` → `grpo-v4-step6`) included 390 hand-templated synthetic trajectories that were never replayed in live Paper. Controlled evaluation revealed two critical lessons:
1. While `grpo-v4-step6` improved `iron_age` (`83.3% → 91.7%`), cut invalid tool calls `5×` (`99 → 19`), and raised frozen 50-QA rubric scores (`31/50 → 34/50`), it regressed overall 4-task solve rate (`93.8% → 89.6%`) due to `smelting` (`11/12 → 8/12`) and scored `0%` on `portal_frame_drill`.
2. Replacing templated synthetic rows with **18 live-Paper verified `portal_frame_drill` demonstrations** (`306` unique rows across `14` biomes) initially still scored `0/12` at `1×` weighting (`8.5%` of a `3,191`-row 1-epoch mix) because the model never executed the turn-1 cobblestone pedestal anchor (`0/12`). Upsampling ONLY those verified live-Paper portal rows to **`4×` exact exposures** (`4,007` train rows, `0` templated synthetic rows, `seed=42`, `lr=2e-5`, 1 epoch from `sft-v2-merged`) produced `sft-verified-v5-4x/checkpoint-246`:
   - Turn-1 `place(cobblestone)` jumped `0/12 → 8/12` on dev spawns (`2000001..2000006` × 2) and **`10/12`** on frozen final test spawns (`3000000..3000005` × 2).
   - Dev `portal_frame_drill` jumped from `0/11` (Base) and `0/12` (`sft-verified-v5` 1×) to **`5/12 (41.7%)`** real Paper Nether entries.

## 3. Verified Results (`sft-verified-v5-4x/checkpoint-246` vs Controls)

### A. Frozen Final `portal_frame_drill` (`3000000..3000005` × 2, Provided Kit, First-Completed Traces)
`portal_frame_drill` spawns the player with `{"obsidian": 12, "cobblestone": 16, "flint_and_steel": 1}` (`tasks.py:173`, 60-turn cap) to isolate 4×5 portal construction, ignition, and Nether entry (not from-scratch gathering).

| Metric | `Base BF16` (`n=11` matched) | `sft-verified-v5-4x` (`n=11` matched) | `sft-verified-v5-4x` (All `n=12`) |
|---|---:|---:|---:|
| **Solved (`root_reached` + Paper `in nether` obs)** | 0/11 (0.0%) | **2/11 (18.2%)** | **2/12 (16.7%)** |
| **Mean Objective / Max Objective** | 0.0284 / 0.0625 | **0.2557 / 1.0000** | **0.2396 / 1.0000** |
| **Episodes `> 0.0625`** | 0/11 | **4/11** | **4/12** |
| **Mean Game Turns (max 60)** | 58.45 | **49.91** | **50.75** |
| **Invalid Tool Calls (`score.invalid_actions`)** | 84 | **35** | **40** |

Scrubbed 17-turn tool/action + observation traces for both final Nether entries (`3000003:r0` → `soul_sand_valley`, `3000002:r1` → `nether_wastes`, zero reasoning/scripts/secrets) are in `FINAL_PORTAL_EVIDENCE_SCRUBBED.md`.

### B. Controlled 4-Task Suite (`1000000..1000005` × 2, `n=48`) & Frozen 50-QA Rubric

| Model | 4-Task Overall (48) | `wood` | `stone` | `smelting` | `iron` | 43 Common Wins Game Turns (vs Base) | Invalid Calls (48) | Deaths | Frozen 50-QA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base BF16` | 45/48 (93.8%) | 12/12 | 12/12 | 11/12 | 10/12 | 1,470 first-completed / 1,474 returned | 97 first-completed / 99 returned | 1 | 31/50 (62.0%) |
| `sft-knowledge-v4` | 43/48 (89.6%) | 12/12 | 12/12 | 10/12 | 9/12 | — | 9/1402 | 3 | 33/50 (66.0%) |
| `grpo-v4-step6` | 43/48 (89.6%) | 12/12 | 12/12 | 8/12 | **11/12** | — | 19/1746 | 5 | **34/50 (68.0%)** |
| **`sft-verified-v5-4x`** | **45/48 (93.8%)** | 12/12 | 12/12 | **11/12** | 10/12 | **1,260 first-completed (-14.3%) / 1,261 returned (-14.5%)** | **27/1647 (both)** | 4 | 30/50 (60.0%) |

## 4. Platforms Used

- **Modal (`partner_tracks: ["modal"]`):** Ran all Halo BF16 LoRA SFT jobs (`1× B200` in `modal_sft.py`, including `sft-v2-merged` and `sft-verified-v5-4x/checkpoint-246`, `$3.19`), all controlled parallel Paper 1.21.4 + Mineflayer gameplay and portal evaluations (`1× H100` vLLM in `modal_eval.py` + `6`–`12` CPU shards), frozen 50-QA rubric evaluations (`1× B200` in `modal_eval_qa_100.py`), and persistent checkpoint/log volume storage (`halo-mc-sft`, `halo-mc-eval`).
- **HuggingFace Jobs:** Ran CPU-only live Paper 1.21.4 smoke tests and verified portal demonstration collection (`18` episodes across `14` biomes, `~$0.03`), plus earlier online environmental GRPO exploration (`rtx-pro-6000x2`).

## 5. Limitations & Honest Trade-Offs

- **No from-scratch Nether claim:** `sft-verified-v5-4x` is **untested** on from-scratch `into_the_nether` (the earlier `0/8` result was on older `sft-knowledge-v3`); `portal_frame_drill` starts with obsidian, cobblestone, and flint and steel.
- **Z-axis demo limitation:** All 18 verified portal demonstrations align along the Z axis.
- **Same-world evaluation:** Paper `server.properties` fixes `level-seed=halo`; test seeds evaluate held-out spawn locations rather than independent map seeds.
- **QA & death trade-offs:** `sft-verified-v5-4x` dipped `-1` on frozen 50-QA (`31/50 → 30/50`) and had `4` deaths vs `1` on Base in the 4-task suite.
- **Disclosed automatic retries:** Both 4-task runs and the final Base portal run experienced Modal shard restarts on connection errors (`BASELINE_PARITY_AUDIT.md`, `paired_report.json`, `retry_audit.json`). On 4-task invalid actions, returned `episodes.json` is `99` vs `27` while strict first-completed traces are `97` vs `27`.
