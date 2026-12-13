# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: modal
- Team lead: @PanchoK50
- Branch of the public fork that holds the final code: pancho/minecraft-knowledge-sft (private draft; not yet pushed to public fork)

## What changed and why

We built a live Paper 1.21.4 + Mineflayer 15-tool Minecraft environment integrated with Halo's BF16 LoRA SFT and asynchronous environmental GRPO trainers, and post-trained `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) through gameplay warm-start SFT, Minecraft survival QA + spatial SFT (`sft-knowledge-v4`), and online environmental GRPO (`grpo-v4-step6`) against 16 parallel Paper servers.

## Result

Measured on Modal (1× B200 vLLM + 12 Paper 1.21.4 shards, `--history-turns 0 --keep-last-observations 3`, 6 held-out spawn locations `1000000..1000005` on the fixed `halo` world × 2 repeats = 12 episodes per task, `0` infra failures) and on a frozen paraphrase-audited 50-question Minecraft QA rubric benchmark (`do_sample=False`, `reasoning_effort=low`):

- **Overall 4-task solve rate (regression reported prominently):** `93.8%` (`45/48`, Base BF16) → `89.6%` (`43/48`, `grpo-v4-step6`), driven by `smelting` (`91.7%` → `66.7%`)
- `wood_age`: `100.0%` → `100.0%`, mean turns `18.6` → `13.3`
- `stone_age`: `100.0%` → `100.0%`, mean turns `27.1` → `20.8`
- `smelting`: `91.7%` → `66.7%`
- `iron_age`: `83.3%` → `91.7%`, mean objective `0.929` → `0.968`
- 40 mutually solved episodes total turns: `1,295` → `1,140`
- Invalid tool calls (48 matched episodes): `99` → `19`
- Frozen held-out 50-QA rubric score: `62.0%` → `68.0%`

## How to reproduce

```bash
# Base model (Modal 1x B200 + 12 Paper CPU shards, ~55 minutes)
modal run competition/minecraft/deploy/modal_eval.py \
  --run eval-base \
  --serve "unsloth/gpt-oss-20b-BF16" \
  --tasks wood_age,stone_age,smelting,iron_age \
  --seeds 6 --repeats 2 --shards 12 \
  --history-turns 0 --keep-last-observations 3 \
  --out /tmp/mc-eval

# Trained checkpoint (replace with public HF repo ID once published, or Modal volume path)
modal run competition/minecraft/deploy/modal_eval.py \
  --run eval-grpo-v4-step6 \
  --serve "/models/checkpoints/grpo-v4-step6" \
  --tasks wood_age,stone_age,smelting,iron_age \
  --seeds 6 --repeats 2 --shards 12 \
  --history-turns 0 --keep-last-observations 3 \
  --out /tmp/mc-eval
```

Runs on 1× B200 GPU + 12 Paper CPU shards on Modal (~55 minutes per model); the secondary frozen 50-QA rubric check (`modal_eval_qa_100.py` on `mc-qa-heldout-50.json`) runs on 1× B200 in ~3 minutes.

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

- **Overall regression:** 4-task solve rate regressed (`93.8%` → `89.6%`) due to `smelting` (`66.7%` vs `91.7%`) even as `iron_age` improved (`83.3%` → `91.7%`) and invalid tool calls fell 5×.
- **Unsolved portal tasks:** `into_the_nether` from scratch and `portal_frame_drill` dev gating remain unsolved without verified live-Paper portal demonstrations.
- **Data & split caveats:** SFT v4 included 390 templated synthetic rows not replayed in live Paper. Test seeds evaluate held-out spawn locations on the fixed `halo` world seed rather than independent map seeds.
- **Open submission blockers (private draft, `final_review: false`):** Public HF checkpoint/dataset, public writeup, and X post are not yet published; `result.seed` is `null` (no explicit `--seed` override was passed to HF GRPO v4); controlled gameplay eval ran `repeats=2` on Modal (~55 min/model) rather than a single-node no-token 3-repeat judge command.

## Acknowledgment

- Rules read and accepted by: @oreoleo4103, 2026-12-04
- Rules read and accepted by: @PanchoK50, 2026-12-05
- Rules read and accepted by: @chrissiwaffler, 2026-12-06
