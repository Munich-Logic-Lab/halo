---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
tags:
  - halo-competition
  - white-circle
  - minecraft
  - grpo
  - sft
  - gpt-oss-20b
  - reinforcement-learning
---

# GPT-OSS-20B Minecraft Agent (White Circle Halo Competition)

> **Submitted for the White Circle Halo Competition (`ft-gpt-oss` track).**

## Model Summary

This checkpoint (`grpo-v4-step6`) is a post-trained **GPT-OSS-20B** (`openai/gpt-oss-20b`, initialized from `unsloth/gpt-oss-20b-BF16`) trained with **Halo** for long-horizon tool-using survival play on real **Paper 1.21.4 Minecraft servers** via Mineflayer.

Training proceeded in three stages using Halo's BF16 LoRA SFT and asynchronous environmental GRPO trainers:
1. **Gameplay Warm-Start SFT (`sft-v2`):** Supervised fine-tuning on successful multi-turn Minecraft survival trajectories.
2. **Knowledge & Spatial SFT (`sft-knowledge-v4`):** Added curated Minecraft 1.21.4 survival QA (filtered from `Delta-Vector/Hydrus-Minecraft-QA` and `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`) plus 15-tool spatial (`scan` + nearest-block `(x, y, z)`) formatting.
3. **Online Environmental GRPO (`grpo-v4-step6`):** Live reinforcement learning against 16 parallel Paper 1.21.4 servers (`smelting` 30%, `iron_age` 50%, `into_the_nether` 20%, `max_turns=70`, `lr=1e-5`, `MAX_TRAIN_ROW_TOKENS=6144`) on 2× RTX PRO 6000 GPUs (HuggingFace Jobs).

## Controlled Evaluation Results

All Minecraft evaluations below were run under **identical conditions** on Modal (`--history-turns 0 --keep-last-observations 3`, 15-tool harness, 6 held-out spawn locations on the fixed `"halo"` world × 2 repeats = 48 episodes per model, `0` infra failures):

| Task | Base BF16 | `sft-knowledge-v4` | `grpo-v4-step6` |
|---|---:|---:|---:|
| `wood_age` | `12/12` (`100.0%`), `18.6` turns | `12/12` (`100.0%`), **`12.8` turns** | `12/12` (`100.0%`), `13.3` turns |
| `stone_age` | `12/12` (`100.0%`), `27.1` turns | `12/12` (`100.0%`), `21.8` turns | `12/12` (`100.0%`), **`20.8` turns** |
| `smelting` | **`11/12` (`91.7%`)**, `46.7` turns | `10/12` (`83.3%`), **`32.8` turns** | `8/12` (`66.7%`), `54.5` turns |
| `iron_age` | `10/12` (`83.3%`), `56.8` turns (`0.929` obj) | `9/12` (`75.0%`), `49.4` turns (`0.901` obj) | **`11/12` (`91.7%`)**, `56.9` turns (**`0.968` obj**) |
| **Overall (48 eps)** | **`45/48` (`93.8%`)**, `37.3` turns | `43/48` (`89.6%`), **`29.2` turns** | `43/48` (`89.6%`), `36.4` turns |
| **40/48 3-way mutual solves** | `1,295` turns (`32.4`/ep) | **`932` turns (`23.3`/ep, `-28.0%`)** | `1,140` turns (`28.5`/ep, `-12.0%`) |

- **Invalid tool calls (Base vs. `grpo-v4-step6`, matched 48 eps):** Reduced **5×** from `99/1,789` (`5.5%`) to **`19/1,746` (`1.1%`)**.
- **Frozen Paraphrase-Audited Held-Out 50-QA (`mc-qa-heldout-50.json`, 0 exact / 0 near-duplicate overlap across 895 SFT+dev prompts):**
  - Base BF16: `31/50` (`62.0%`)
  - `sft-v2-merged`: `31/50` (`62.0%`)
  - `sft-knowledge-v4`: `33/50` (`66.0%`)
  - **`grpo-v4-step6`: `34/50` (`68.0%`)** (`+3` net vs. Base: 10 gains / 7 losses; `+1` net vs. SFT v4: 2 gains / 1 loss; note: 8 Base & 6 SFT-v2 outputs included an `analysis` preamble vs. 0 on SFT-v4/GRPO).

## Known Limitations

- Early-game progression (`wood_age`–`iron_age`) is already `93.8%` saturated for Base BF16 on the upgraded 15-tool harness; `grpo-v4-step6` improved `iron_age` (`+8.3 pp` vs. Base, `+16.7 pp` vs. SFT v4) and cut invalid tool calls 5×, but dipped on `smelting` (`8/12` vs. `11/12`).
- Neither Base BF16 nor `sft-knowledge-v4` solved `portal_frame_drill` (`0/11` and `0/12`, max objective `0.0625`), showing that 3D multi-block portal construction requires verified live-environment demonstrations before RL exploration can succeed.
- SFT v4 included 390 templated synthetic rows that were not replayed through Mineflayer; we subsequently built a live-environment verified collector (`collect_verified_portal_demos.py`) and geometry-checked portal drill (`portal_frame_drill`) for future iterations.

## License & Attribution

Built with [White Circle Halo](https://github.com/whitecircle/halo), [Mineflayer](https://github.com/PrismarineJS/mineflayer), and [Paper 1.21.4](https://papermc.io). Knowledge QA rows derived from `Delta-Vector/Hydrus-Minecraft-QA` and `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`.
