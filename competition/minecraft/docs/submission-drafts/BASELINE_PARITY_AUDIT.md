# Baseline Parity Audit (`Base BF16` vs `sft-verified-v5-4x/checkpoint-246`)

This audit verifies environment, tool-schema, history, task-input, runner, retry, and scoring parity between the saved `unsloth/gpt-oss-20b-BF16` baseline runs and the frozen `sft-verified-v5-4x/checkpoint-246` candidate runs across all three evaluation suites. **No new compute was launched for this audit.**

---

## 1. Suite-by-Suite Parity Matrix

| Dimension | 4-Task Suite (`1000000..1000005` × 2) | Final `portal_frame_drill` (`3000000..3000005` × 2) | Frozen 50-QA Rubric (`mc-qa-heldout-50.json`) |
|---|---|---|---|
| **Game fixes (`mineflayer/src/actions.js`, `leo/own-air`, `mcgame/server.py`)** | **MATCH** — `git diff 45989e14..7fbb21f3` has `0` changes in `actions.js`, `mcgame/`, or `agent/`. | **EXACT MATCH** — both runs launched from commit `6ae48b46`. | N/A (text QA). |
| **`episode.js` / `tasks.py`** | **FLAGGED MINOR DIFF (non-overlapping):** commit `45989e14` added `bestPortalFrameMatch` (`world:obsidian_blocks`, `world:nether_portal`) and `portal_frame_drill`/`obsidian_cast_drill` around the time of the earlier `base-bf16` run (`2026-12-13 04:50 UTC`). Those stats/tasks are unused by `wood_age`, `stone_age`, `smelting`, and `iron_age`. | **EXACT MATCH** — identical `bestPortalFrameMatch` and `portal_frame_drill` kit (`{"obsidian": 12, "cobblestone": 16, "flint_and_steel": 1}`). | N/A. |
| **Tool schemas** | **MATCH** — identical 15-tool `TOOL_SCHEMAS`. | **EXACT MATCH** — identical 15-tool `TOOL_SCHEMAS`. | N/A. |
| **History & observation window** | **MATCH** — `--history-turns 0 --keep-last-observations 3`, `fresh_world=True`, `level-seed=halo`. | **EXACT MATCH** — `--history-turns 0 --keep-last-observations 3`, `fresh_world=True`, `level-seed=halo`. | **EXACT MATCH** — greedy (`do_sample=False`), `reasoning_effort=low`. |
| **Task inputs & grid** | **MATCH** — exact `4 tasks × 6 spawns (1000000..1000005) × 2 repeats = 48` episodes. | **MATCHED `n=11` (1 Base infra failure)** — `3000000..3000005` × 2; Base `3000003:r1` failed (`[Errno 104]`) and app was stopped at `$4.767` during retry. | **EXACT MATCH** — frozen 50 items, deterministic `_score_rubric`. |
| **Evaluation runner code** | **FLAGGED MINOR DIFF:** `modal_eval.py` changed only `--only` summary metadata formatting between `45989e14` and `7fbb21f3` (not exercised in 4-task runs). | **EXACT MATCH** — identical `modal_eval.py` (`6ae48b46`). | **FLAGGED MINOR DIFF:** `modal_eval_qa_100.py` changed only default CLI fallbacks (not used when `--benchmark`, `--checkpoints`, `--out` are passed). |
| **Automatic shard retries & duplicates** | **BOTH HAD SHARD RETRIES (FLAGGED BELOW)** — 50 trace files for 48 keys in BOTH `base-bf16` and `sft-verified-v5-4x`. | **ASYMMETRIC (FLAGGED BELOW)** — Base had 14 trace files (`3000003:r1` failed, `3000003:r0` duplicated); `v5-4x` had 12 trace files, `0` retries. | **EXACT MATCH** — `0` retries. |

---

## 2. Explicit Retry & Duplicate Trace Audit (No Best-of Selection)

### A. Earlier 4-Task `base-bf16` (`2026-12-13 04:50 UTC`, `50` trace files on `halo-mc-eval`)
- `iron_age:1000002:r0`: attempt 1 (`20261213T045348Z_2c18f786`) terminated mid-episode (`34` game turns, `done=False`, `obj=0.5714`); Modal auto-retried (`20261213T050156Z_2a71c05f`, `49` game turns, `done=True`, `obj=1.0`).
- `stone_age:1000002:r0`: duplicated when that shard restarted — first-completed (`20261213T045004Z_82f32f4a`) solved in **`26` game turns (`obj=1.0`)**, returned retry (`20261213T045814Z_70fdf01d`) solved in `30` game turns (`obj=1.0`).

### B. Newer 4-Task `sft-verified-v5-4x` (`2026-12-13 15:37 UTC`, `50` trace files on `halo-mc-eval`)
- `iron_age:1000001:r0`: attempt 1 (`20261213T154153Z_6a55906e`) failed mid-episode (`36` game turns, `done=False`, `[Errno 104] Connection reset by peer`); Modal auto-retried (`20261213T154958Z_0c620d1b`, `45` game turns, `done=True`, `obj=1.0`).
- `stone_age:1000001:r1`: failed before trace start (`[Errno 111] Connection refused`); Modal auto-retried (`done=True`, `obj=1.0`).
- `stone_age:1000001:r0`: duplicated when that shard restarted — first-completed (`20261213T154005Z_c5da7920`) solved in **`24` game turns (`obj=1.0`)**, returned retry (`20261213T154747Z_4405ece6`) solved in `25` game turns (`obj=1.0`).

**Impact of strict first-completed turns & invalid actions on 43 common 4-task wins:**
- Returned `episodes.json`: Base `1,474` vs `v5-4x` `1,261` game turns (`-14.5%`), invalid actions **`99` vs `27`**.
- Strict first-completed traces: Base `1,470` (`-4` on `stone_age:1000002:r0`) vs `v5-4x` `1,260` (`-1` on `stone_age:1000001:r0`) game turns (**`-14.3%`**); invalid actions **`97` vs `27`** (`stone_age:1000002:r0` had `1` invalid action on its first-completed trace vs `3` on the returned retry; `v5-4x` stays `27` under both definitions). Solve rates (`45/48` vs `45/48`) are unchanged.

### C. Frozen Final `portal_frame_drill` (`3000000..3000005` × 2)
- `final-portal-base-bf16` (`14` trace files): `3000003:r1` failed (`[Errno 104]`) and app was stopped during retry (`$4.767`); `3000003:r0` duplicated (`first_completed` `obj=0.0` used strictly, NOT retry `obj=0.0625`).
- `final-portal-sft-verified-v5-4x` (`12` trace files): `0` failures, `0` duplicates, `0` retries (`mismatches_vs_returned = []`).

---

## 3. Explicit Remaining Gaps

1. **Temporal separation on 4-task runs:** `base-bf16` (`04:50 UTC`) and `sft-verified-v5-4x` (`15:37 UTC`) ran in separate Modal jobs ~11 hours apart, both with automatic Modal shard retries on connection errors.
2. **Same-world limitation:** Paper `server.properties` fixes `level-seed=halo`; all test seeds evaluate held-out spawn coordinates/biomes on the same world seed rather than independent map seeds.
3. **Portal drill scope:** `portal_frame_drill` provides `{"obsidian": 12, "cobblestone": 16, "flint_and_steel": 1}` and tests frame construction, ignition, and Nether entry; it is **not** a from-scratch Nether completion (`sft-verified-v5-4x` is **untested** on from-scratch `into_the_nether`; the earlier `0/8` result was on older `sft-knowledge-v3`).
4. **QA trade-off:** `sft-verified-v5-4x` scored `30/50 (60.0%)` on the frozen 50-QA rubric (`-1` vs Base `31/50`, `-4` vs `grpo-v4-step6` `34/50`).
