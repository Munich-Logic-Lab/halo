# HF Evaluation Audit Report — Base BF16 vs SFT v5 (`halo-eval-1213`)

**Prepared for:** Leo (`@oreoleo4103`) & Codex  
**Audit Date:** 2026-12-14 00:23 CET (2026-12-13 23:23 UTC)  
**Audit Script & Raw Data:** `/tmp/halo-hf-audit/audit.py`, `/tmp/halo-hf-audit/audit_summary.json`  
**Source Bucket:** `panchok/halo-eval-1213` (`base/` 196 files, `v5/` 197 files)

## 1. Run Metadata

| Job | HF Job ID | Model | Hardware | Status | Runtime |
|---|---|---|---|---|---:|
| `halo-preflight` | `6b1f0d6283f78225c4a3362d` | Recorder preflight | CPU | `ERROR` (10s chunk-load timeout on cold spawn `8888888`) | `4m 33s` |
| `halo-preflight2` | `6b1f0e9783f78225c4a339ae` | Recorder preflight | CPU | `COMPLETED` (`test.mp4` 18.2 KB) | `5m 13s` |
| `halo-base` | `6b1f0eb0cc12545d656732d4` | `unsloth/gpt-oss-20b-BF16` | `1× RTX PRO 6000` | `COMPLETED` | `1h 47m` |
| `halo-v5` | `6b1f0ff583f78225c4a33d74` | `munichlogiclab/halo-minecraft-gpt-oss-20b-sft-v5` | `1× RTX PRO 6000` | `COMPLETED` | `1h 39m` |

---

## 2. `portal_frame_drill` (Supplied-Kit Portal Drill, `3000000..3000005` × 3 Repeats)

> **Scope note:** `portal_frame_drill` starts with obsidian, cobblestone, and flint & steel (supplied kit, 60-turn cap). It tests frame construction, ignition, and Nether entry — **not** empty-inventory survival.

### Summary (Matched `n = 17` vs All `n = 18`)

One episode — `halo-base` `(3000000, r0)` — failed with `TimeoutError: timed out`. It is excluded from the matched comparison (`n = 17`) rather than counted as a model loss.

| Split | Model | Completed | Errors | Verified Crossings | Mean Objective | Mean Game Turns | Invalid Actions | Deaths | Valid `.mp4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Matched (`n = 17`)** | **Base BF16** | `17/17` | `0` | **`0 / 17` (`0.0%`)** | `0.0221` | `55.29` | `130` | `1` | `17/17` |
| **Matched (`n = 17`)** | **SFT v5** | `17/17` | `0` | **`5 / 17` (`29.4%`)** | **`0.3529`** | **`47.76`** | **`36`** | **`0`** | `17/17` |
| All attempted (`n = 18`) | Base BF16 | `17/18` | `1` (`3000000:r0`) | `0 / 17` (`0.0%`) | `0.0221` | `55.29` | `130` | `1` | `18/18` |
| All attempted (`n = 18`) | SFT v5 | `18/18` | `0` | **`5 / 18` (`27.8%`)** | `0.3368` | `48.44` | `43` | `0` | `18/18` |

### Verified Nether Crossings (All 5 Independently Confirmed in `.steps.jsonl`)

Every solved episode was audited directly against `.steps.jsonl`: all 5 show `root_reached = true`, `objective = 1.0`, `milestones_reached` containing `nether`, `0` invalid actions, and genuine Paper 8:1 Overworld → Nether coordinate transitions:

| Seed | Repeat | Game Turns | Overworld Last Coords | Nether Coords (8:1) | Video Duration & Size | Local `.mp4` Path |
|---:|---:|---:|---|---|---:|---|
| `3000004` | `r0` | `17` | `[1634299, 65, 135162]` | `[204303, 87, 16885]` | `31.0s` (`639 KB`) | `/tmp/halo-hf-audit/v5/portal_frame_drill/3000004-r0/logs/22fbc64c761f416295115cb6638e59c4.mp4` |
| `3000004` | `r1` | `17` | `[1634299, 65, 135162]` | `[204303, 87, 16885]` | `31.5s` (`736 KB`) | `/tmp/halo-hf-audit/v5/portal_frame_drill/3000004-r1/logs/26a61c7e5fb949b98357243dda636672.mp4` |
| `3000005` | `r1` | `29` | `[1773567, 86, -888832]` | `[221696, 73, -111102]` | `172.0s` (`8.58 MB`) | `/tmp/halo-hf-audit/v5/portal_frame_drill/3000005-r1/logs/250bd3ce2ab440be82bb63a6b5b8fb21.mp4` |
| `3000004` | `r2` | `30` | `[1634299, 65, 135163]` | `[204303, 87, 16886]` | `69.0s` (`1.17 MB`) | `/tmp/halo-hf-audit/v5/portal_frame_drill/3000004-r2/logs/0c94a797d9704d18b7608f00599a2db3.mp4` |
| `3000005` | `r2` | `17` | `[1773567, 86, -888832]` | `[221696, 73, -111102]` | `43.5s` (`915 KB`) | `/tmp/halo-hf-audit/v5/portal_frame_drill/3000005-r2/logs/a18a996759e5467c9f685954c6d1bcc0.mp4` |

### Per-Episode Breakdown (`portal_frame_drill`)

| Seed | Repeat | Base Status / Obj / Turns / Inv | V5 Status / Obj / Turns / Inv |
|---:|---:|---|---|
| `3000000` | `r0` | `ERROR (TimeoutError)` (excluded from matched) | `ok` / `0.0625` / `60` / `7` |
| `3000001` | `r0` | `ok` / `0.0625` / `60` / `12` | `ok` / `0.0000` / `60` / `2` |
| `3000002` | `r0` | `ok` / `0.0000` / `60` / `13` | `ok` / `0.0000` / `60` / `4` |
| `3000003` | `r0` | `ok` / `0.0625` / `60` / `8` | `ok` / `0.1875` / `60` / `2` |
| `3000004` | `r0` | `ok` / `0.0000` / `60` / `8` | **`ok` / `1.0000` / `17` / `0` (VERIFIED)** |
| `3000005` | `r0` | `ok` / `0.0000` / `60` / `7` | `ok` / `0.0625` / `60` / `3` |
| `3000000` | `r1` | `ok` / `0.0000` / `60` / `3` | `ok` / `0.0625` / `60` / `1` |
| `3000001` | `r1` | `ok` / `0.0000` / `26` / `7` | `ok` / `0.0625` / `60` / `4` |
| `3000002` | `r1` | `ok` / `0.0625` / `60` / `4` | `ok` / `0.0625` / `54` / `2` |
| `3000003` | `r1` | `ok` / `0.0000` / `57` / `10` | `ok` / `0.0625` / `60` / `4` |
| `3000004` | `r1` | `ok` / `0.0000` / `60` / `9` | **`ok` / `1.0000` / `17` / `0` (VERIFIED)** |
| `3000005` | `r1` | `ok` / `0.0000` / `43` / `6` | **`ok` / `1.0000` / `29` / `0` (VERIFIED)** |
| `3000000` | `r2` | `ok` / `0.0000` / `60` / `9` | `ok` / `0.0625` / `60` / `1` |
| `3000001` | `r2` | `ok` / `0.0000` / `60` / `8` | `ok` / `0.1875` / `60` / `8` |
| `3000002` | `r2` | `ok` / `0.0625` / `60` / `9` | `ok` / `0.1875` / `48` / `2` |
| `3000003` | `r2` | `ok` / `0.0000` / `60` / `4` | `ok` / `0.0625` / `60` / `3` |
| `3000004` | `r2` | `ok` / `0.0625` / `57` / `9` | **`ok` / `1.0000` / `30` / `0` (VERIFIED)** |
| `3000005` | `r2` | `ok` / `0.0625` / `37` / `4` | **`ok` / `1.0000` / `17` / `0` (VERIFIED)** |

---

## 3. `into_the_nether` (Empty-Inventory Survival, `5000000..5000002`, `r0`, 300-Turn Cap)

> **Honest result:** Neither model entered the Nether from an empty inventory (`0/3` vs `0/3`). Both topped out at `iron_ingots` (`0.4595`).

| Seed | Model | Status | Objective | Turns | Deaths | Invalid Actions | Highest Milestone | Video |
|---:|---|---|---:|---:|---:|---:|---|---:|
| `5000000` | Base BF16 | `ok` | `0.4595` | `300` | `4` | `10` | `iron_ingots` | `1219.5s` (valid) |
| `5000000` | SFT v5 | `ok` | `0.1892` | `300` | `13` | `7` | `wooden_pickaxe` | `1317.0s` (valid) |
| `5000001` | Base BF16 | `ok` | `0.3243` | `300` | `6` | `9` | `stone_pickaxe` | `1787.5s` (valid) |
| `5000001` | SFT v5 | `ok` | `0.4595` | `300` | `5` | `4` | `iron_ingots` | `1407.0s` (valid) |
| `5000002` | Base BF16 | `ok` | `0.4595` | `121` | `2` | `9` | `iron_ingots` | `702.5s` (valid) |
| `5000002` | SFT v5 | `ok` | `0.4595` | `300` | `11` | `8` | `iron_ingots` | `1698.5s` (valid) |

- **Mean objective:** Base `0.4144` vs SFT v5 `0.3694` (`0/3` solved for both).
- **Invalid actions:** Base `28` vs SFT v5 `19` (`-32%`).
- **Deaths:** Base `12` (`4.0/ep`) vs SFT v5 `29` (`9.67/ep`) — consistent with our earlier 4-task finding that SFT v5 has slightly higher death rate in survival.

---

## 4. Video Integrity & Error Audit

- **Video integrity (`ffprobe`):** **`42 / 42` `.mp4` recordings** (`21/21` Base, `21/21` V5) are present, non-empty, and decodable with valid video streams and non-zero durations (`31.0s` to `1787.5s`).
- **Errors disclosed:**
  - `halo-base` `(portal_frame_drill, 3000000, r0)`: `TimeoutError: timed out` (still recorded a valid `296.0s` video; excluded from matched `n = 17`).
  - `halo-v5`: `0` errors across all `21` episodes (`18` portal + `3` survival).
- **No repo files or Codex scripts were modified.**
