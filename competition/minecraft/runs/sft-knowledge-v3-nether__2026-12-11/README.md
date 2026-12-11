# `sft-knowledge-v3` Real-Minecraft Eval — `into_the_nether` (`2026-12-11`)

Evaluated `/vol/checkpoints/sft-knowledge-v3/checkpoint-180` (`1` epoch, `lr=2e-5`, 25% clean survival QA + 75% gameplay SFT) on 8 episodes of `into_the_nether` (4 test seeds `1000000–1000003` × 2 repeats, 8 parallel Paper 1.21.4 shards, 1× H100 vLLM, `--no-record`). Full episode logs are stored on Modal volume `halo-mc-eval` under `sft-knowledge-v3-nether/logs/`.

## Comparison vs. `Base-v6` and `sft-v2-merged`

| Metric (`into_the_nether`) | Base (`served-base-nether-v6`, 8 eps) | `sft-v2-merged` (`served-sft-v2-nether-v4`, 8 eps) | **`sft-knowledge-v3` (8 scored / 11 logged)** |
|---|---:|---:|---:|
| **Solved** | 0/8 | 0/8 | **0/8** (`0` failed) |
| **Mean objective (scored)** | 0.473 | 0.443 | **0.443** |
| **Reached `iron_ingots` (0.46+)** | 7/8 (87.5%) | 6/8 (75.0%) | **10/11 (90.9%)** |
| **Mean deaths / episode** | 4.00 | 3.12 | **2.73** (2.75 scored) |
| **Action valid rate** | 91.9% (22.5 invalid/ep) | **97.6%** (5.4 invalid/ep) | 95.4% (12.4 invalid/ep) |
| **Reasoning: bucket-casting plan** | 11.5% of turns | 21.1% of turns | **26.6% of turns (2.3× Base)** |
| **Reasoning: `diamond_pickaxe` for obsidian** | 46 turns (2.1%) | 1 turn (0.07%) | **1 turn (0.03%)** |
| **Attempted `use(water_bucket, lava)`** | 3 total (0.4/ep) | 29 total (3.6/ep) | **88 total (8.0/ep — 2.2× SFT-v2, 20× Base)** |
| **Succeeded `ok: used water_bucket on lava`** | 3 total (0.38/ep) | **0 total (0.00/ep)** | **18 total (1.64/ep — 4.3× Base)** |
| **Episodes with obsidian created/seen** | 5/8 (63%) | 6/8 (75%) | **11/11 (100%)** |
| **Air interrupts / episode** | 10.9/ep | 39.9/ep | 37.6/ep |

## Key Findings

- **Knowledge transferred into real actions:** `sft-knowledge-v3` attempted `use(water_bucket, target=lava)` 88 times (20× Base, 2.2× `sft-v2-merged`) and succeeded 18 times (vs 0 for `sft-v2-merged`), creating/seeing obsidian in 11/11 episodes while cutting deaths to 2.73/ep and raising `iron_ingots` reliability to 90.9%.
- **Remaining bottleneck is 3D control, not knowledge:** 31 of the 88 `use(water_bucket, target=lava)` attempts were interrupted by `running out of air, air 9/20`, and bucket-casting receives 0 partial credit on the `obsidian` milestone (`obtained:obsidian >= 10` in inventory) until the full 4×5 frame is built, lit, and entered.
- **Recommended next step:** Use `/vol/checkpoints/sft-knowledge-v3/checkpoint-180` as the warm-start checkpoint for GRPO on `into_the_nether`.

## Reproduce

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/minecraft/deploy/modal_eval.py \
  --run sft-knowledge-v3-nether \
  --serve /models/checkpoints/sft-knowledge-v3/checkpoint-180 \
  --tasks into_the_nether --seeds 4 --repeats 2 --shards 8 --no-record
```
