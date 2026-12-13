# Post-Training GPT-OSS-20B for Real Interactive Minecraft with Halo

**White Circle Halo Competition — `ft-gpt-oss` Track**  
**Team:** Munich Logic Lab (`@PanchoK50`, `@oreoleo4103`, `@chrissiwaffler`)  
**Base Model:** `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`)

---

## 1. What We Built

We built an end-to-end **real Minecraft 1.21.4** post-training environment and RL pipeline on top of **Halo** (`halo/trainers/grpo/`), connecting Halo's asynchronous vLLM rollout engine and BF16 LoRA trainer to fleets of live **Paper 1.21.4** Minecraft servers controlled by **Mineflayer** bots through a 15-tool function-calling interface (`goto`, `explore`, `mine`, `craft`, `smelt`, `place`, `use`, `equip`, `attack`, `eat`, `wait`, `scan`, plus inventory/chest/station tools and oxygen tracking).

Using this stack, we trained `gpt-oss-20b` through:
1. **Gameplay SFT (`sft-v2`)** on successful real-server survival trajectories.
2. **Knowledge & Spatial SFT (`sft-knowledge-v4`)** adding curated Minecraft survival QA and 15-tool spatial (`scan` + nearest-block `(x, y, z)`) formatting.
3. **Online Environmental GRPO (`grpo-v4-step6`)** on 16 parallel Paper 1.21.4 servers (`smelting` 30%, `iron_age` 50%, `into_the_nether` 20%) with NCCL weight sync, importance-sampling correction (`is_ess_frac > 0.992`), and live checkpoint backup.

---

## 2. Controlled Evaluation Results

### A. Real Minecraft Progression (Paired 48-Episode Held-Out Suite)

Evaluated on Modal under **identical conditions** (`--history-turns 0 --keep-last-observations 3`, 15-tool harness, 6 held-out spawn locations `1000000..1000005` on the fixed `"halo"` world × 2 repeats = `48` episodes per model, `0` failed episodes; full per-episode rows saved in `episodes.json`):

| Task | `Base BF16` | `sft-knowledge-v4` | `grpo-v4-step6` |
|---|---:|---:|---:|
| `wood_age` | `12/12` (`100.0%`), `18.6` turns | `12/12` (`100.0%`), **`12.8` turns** | `12/12` (`100.0%`), `13.3` turns |
| `stone_age` | `12/12` (`100.0%`), `27.1` turns | `12/12` (`100.0%`), `21.8` turns | `12/12` (`100.0%`), **`20.8` turns** |
| `smelting` | **`11/12` (`91.7%`)**, `46.7` turns | `10/12` (`83.3%`), **`32.8` turns** | `8/12` (`66.7%`), `54.5` turns |
| `iron_age` | `10/12` (`83.3%`), `56.8` turns (`0.929` obj) | `9/12` (`75.0%`), `49.4` turns (`0.901` obj) | **`11/12` (`91.7%`)**, `56.9` turns (**`0.968` obj**) |
| **Overall (48 eps)** | **`45/48` (`93.8%`)**, `37.3` turns | `43/48` (`89.6%`), **`29.2` turns** | `43/48` (`89.6%`), `36.4` turns |
| **40/48 3-way mutual solves** | `1,295` turns (`32.4`/ep) | **`932` turns (`23.3`/ep, `-28.0%`)** | `1,140` turns (`28.5`/ep, `-12.0%`) |

Key findings from matched-key paired analysis:
- **Hardest task (`iron_age`):** Online GRPO (`grpo-v4-step6`) achieved **`91.7%` (`11/12`, `0.968` obj)**, outperforming both `sft-knowledge-v4` (`75.0%`, `+16.7 pp`) and `Base BF16` (`83.3%`, `+8.3 pp`).
- **Execution efficiency:** On the 40 episodes solved by all three models, `sft-knowledge-v4` cut turn count by **`-28.0%`** (`1,295 → 932` turns) and `grpo-v4-step6` cut turn count by **`-12.0%`** (`1,295 → 1,140` turns; on 41 mutual Base/GRPO solves: `-11.3%`, faster on `30/41`).
- **Tool-call reliability:** Across the 48 matched episodes, `grpo-v4-step6` reduced invalid tool calls **5×** compared to Base BF16 (`99/1,789` = `5.5%` → **`19/1,746` = `1.1%`**).

### B. Frozen Paraphrase-Audited Held-Out 50-QA Benchmark

To measure Minecraft domain knowledge without train/test leakage, we authored 50 applied survival questions (`mc-qa-heldout-50.json`), audited them against all `895` QA prompts in SFT `train.jsonl` + dev `mc-qa-100.json` (`0` exact hits, `0` near-duplicates `>= 0.45` Jaccard), and froze the regex rubrics before inference (`do_sample=False`, `reasoning_effort=low`):

| Model | Held-Out 50-QA | Net Delta vs. Base | Avg Length |
|---|---:|---:|---:|
| `Base BF16` | `31/50` (`62.0%`) | — | `49.6` words |
| `sft-v2-merged` | `31/50` (`62.0%`) | `0` | `47.6` words |
| `sft-knowledge-v4` | `33/50` (`66.0%`) | `+2` | `22.3` words |
| **`grpo-v4-step6`** | **`34/50` (`68.0%`)** | **`+3`** | **`22.0` words** |

*Audit caveats:* GRPO vs. SFT v4 is a small `+1` net rubric change (`+2` gains on `ho_26`, `ho_47` and `-1` loss on `ho_06`; `ho_47` matched via `"shared"` despite an incorrect drop detail). vs. Base BF16: `10` gains and `7` losses. Eight Base and six SFT-v2 answers began with an `analysis` preamble (including `4` Base passes) vs. `0` on SFT-v4/GRPO.

### C. Gated Curriculum Investigation: `portal_frame_drill`

Because `wood_age`–`iron_age` was already `93.8%` saturated on Base BF16, we engineered a server-verified, anti-farming single-plane 4×5 hollow portal frame check (`bestPortalFrameMatch` in `episode.js`) and `portal_frame_drill` (`tasks.py`):
- **Live Paper 1.21.4 proof (`smoke_portal_drill.py`):** Confirmed negative control (6 flat obsidian blocks capped at `world:obsidian_blocks=2`, `obj=0.0625`) and positive control (real 4×5 frame → `flint_and_steel` → `goto(target="nether_portal")` → `dim=nether`, `obj=1.000`).
- **Pre-RL Gating Result (dev spawns `2000001..2000006` × 2 repeats, matched non-error `n=11`):** Both Base BF16 and `sft-knowledge-v4` scored **`0/11` solved** (`mean_obj=0.0455`, `max_obj=0.0625`, `0/23` episodes reaching `portal_obsidian_6`). Because variation strictly between `0` and `0.0625` cannot distinguish a vertical frame from a flat line, we intentionally held further RL spend on `portal_frame_drill` until verified live-Paper demonstrations (`collect_verified_portal_demos.py`) unlock nonzero `portal_obsidian_6/10` exploration.

---

## 3. Reproducible Evaluation

```bash
# 1. Held-out 50-question Minecraft Survival QA rubric eval (1x B200, ~3 min)
modal run competition/minecraft/deploy/modal_eval_qa_100.py \
  --benchmark competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json \
  --out /tmp/mc-qa-heldout-50-results.json \
  --checkpoints "unsloth/gpt-oss-20b-BF16,/vol/checkpoints/grpo-v4-step6"

# 2. Controlled 4-task real Minecraft eval — Base BF16 (1x B200 + 12 Paper shards, ~55 min)
modal run competition/minecraft/deploy/modal_eval.py \
  --run eval-base-bf16 \
  --serve "unsloth/gpt-oss-20b-BF16" \
  --tasks wood_age,stone_age,smelting,iron_age \
  --seeds 6 --repeats 2 --shards 12 \
  --history-turns 0 --keep-last-observations 3 \
  --out /tmp/mc-eval-out

# 3. Controlled 4-task real Minecraft eval — Trained GRPO checkpoint (1x B200 + 12 Paper shards, ~55 min)
modal run competition/minecraft/deploy/modal_eval.py \
  --run eval-grpo-v4-step6 \
  --serve "/models/checkpoints/grpo-v4-step6" \
  --tasks wood_age,stone_age,smelting,iron_age \
  --seeds 6 --repeats 2 --shards 12 \
  --history-turns 0 --keep-last-observations 3 \
  --out /tmp/mc-eval-out
```

---

## 4. Platforms Used

- **Modal (`~$199` total):** Hosted all BF16 LoRA SFT runs (`1× B200`, ~18 min/run), parallel Paper 1.21.4 + Mineflayer evaluation fleets (`12` CPU shards + `1× B200` vLLM), frozen 50-QA evaluation, and persistent checkpoint storage (`halo-mc-sft`).
- **HuggingFace Jobs (`~$57` total):** Ran online asynchronous environmental GRPO (`rtx-pro-6000x2`, 2× 96 GB Blackwell, 16 live Paper servers + vLLM + Halo trainer) and `cpu-upgrade` live Paper smoke tests, backed by a private HF Storage Bucket for live checkpoint syncing.
- **OpenRouter (earlier team warm-start collection):** Used during earlier trajectory collection prior to Modal/HF-hosted BF16 runs.

---

## 5. Limits & Honest Trade-offs

- `grpo-v4-step6` improved `iron_age` (`91.7%` vs. `83.3%` Base / `75.0%` SFT v4) and cut invalid tool calls 5×, but dipped on `smelting` (`8/12` vs. `11/12` Base), leaving overall 4-task solve rate at `89.6%` vs. `93.8%` Base.
- `into_the_nether` from scratch remains `0%` solved; `portal_frame_drill` dev gating confirmed both Base and SFT v4 cap at `0.0625` without verified live-Paper portal demonstrations.
- SFT v4 included 390 templated synthetic rows not replayed in live Paper; we did not run an ablation isolating their effect vs. gameplay + QA rows.
- Paper's level seed is fixed at `"halo"`, so test seeds represent held-out spawn locations on the same world seed rather than independent map seeds.
