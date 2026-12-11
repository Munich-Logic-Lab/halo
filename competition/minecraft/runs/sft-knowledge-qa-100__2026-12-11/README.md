# Minecraft Knowledge SFT + 100-Question Survival QA Eval (`2026-12-11`)

## Checkpoints (Modal volume `halo-mc-sft`, none overwritten)

All knowledge SFT runs started from `/vol/checkpoints/sft-v2-merged` on 1× Modal B200 (`lora_r=32`, `lr=5e-5`, `batch_size=16`) and mixed survival-filtered QA from `Delta-Vector/Hydrus-Minecraft-QA` + `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset` + curated 1.21.4 survival QA with the 2,204 GRPO-parity gameplay rows.

| Checkpoint | Modal Path | Training | Final Metrics |
|---|---|---|---|
| Baseline (`sft-v2-merged`) | `/vol/checkpoints/sft-v2-merged` | Gameplay SFT only | 90/95 4-task solved; 0/24 `into_the_nether` |
| `sft-knowledge-v1` | `/vol/checkpoints/sft-knowledge-v1/checkpoint-180` | 1 epoch (180 steps, ~12m), 2,884 rows (~24% QA) | `train_loss=0.8525`, `eval_loss=0.6223`, `eval_mean_token_accuracy=0.7655` |
| `sft-knowledge-v2` | `/vol/checkpoints/sft-knowledge-v2/checkpoint-416` | 2 epochs (416 steps, ~31m), 3,391 rows (35% QA, 240 curated rows) | `train_loss=0.7862`, `eval_mean_token_accuracy=0.766`, `eval_entropy=0.7374` |

## 100-Question Leak-Free QA Benchmark (`mc-qa-100.json`)

- **30 targeted rubric questions** (survival recipes, tool tiers, lava/water, bucket-casting Nether portals, Eyes of Ender math, Ender Dragon).
- **70 completely unseen held-out survival QA pairs** from Hydrus + Aiwensile (0% overlap with all 1,088 train QA questions).
- Evaluated on 1× Modal B200 via `competition/minecraft/deploy/modal_eval_qa_100.py` (3m 39s, greedy decoding `do_sample=False`, `reasoning_effort="low"`).

| Checkpoint | Rubric 30 (strict) | Rubric 30 (actual*) | Held-out 70 Mean Token F1 | Avg Words |
|---|---:|---:|---:|---:|
| `sft-v2-merged` | 18/30 (60.0%) | 18/30 (60.0%) | 0.2779 | 62.6 |
| `sft-knowledge-v1/checkpoint-180` | 20/30 (66.7%) | 20/30 (66.7%) | 0.4682 | 33.0 |
| `sft-knowledge-v2/checkpoint-416` | 20/30 (66.7%) | **21/30 (70.0%)** | **0.4833** | 29.7 |

*\*`sft-knowledge-v2` answered `eyes_12_math` correctly (`6 blaze rods -> 12 blaze_powder + 12 ender pearls`), failing the strict substring check only because it wrote `blaze_powder` with an underscore.*

## Key Takeaways

- Held-out unseen survival QA token F1 rose from **0.2779 → 0.4682 (`v1`) → 0.4833 (`v2`)**, and reasoning-token leaks in answers dropped from 2/30 to 0/30.
- `v2` fixed `bucket_recipe`, `lava_water_flowing`, `portal_min_obsidian`, `eyes_12_math`, and `dragon_crystals`, but 2 epochs on scraped wiki QA regressed 4 basic facts (`table_recipe`, `furnace_recipe`, `cobble_tier`, `lava_water_source`).
- Next step: evaluate `sft-knowledge-v2/checkpoint-416` in real Minecraft via `competition/minecraft/deploy/modal_eval.py --serve /models/checkpoints/sft-knowledge-v2/checkpoint-416`.

## Reproduce

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/minecraft/deploy/modal_eval_qa_100.py
```
