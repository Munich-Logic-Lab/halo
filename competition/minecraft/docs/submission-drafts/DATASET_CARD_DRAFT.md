---
license: apache-2.0
tags:
  - halo-competition
  - white-circle
  - minecraft
  - sft
  - tool-use
---

# Halo Minecraft Post-Training & Evaluation Datasets (White Circle Halo Competition)

> **Created for the White Circle Halo Competition (`ft-gpt-oss` track).**

## Dataset Summary

This repository contains the training mixtures and held-out evaluation benchmarks used to post-train `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) with Halo for real Minecraft 1.21.4 gameplay:

1. **SFT Gameplay + Knowledge Mixture (`sft-knowledge-mix-v4`, `3,329` training rows):**
   - `2,204` multi-turn survival gameplay step rows collected from real Paper 1.21.4 + Mineflayer episodes (`build_sft_dataset.py`).
   - `735` curated & filtered Minecraft survival QA rows (`build_knowledge_sft.py`) derived from public datasets (`Delta-Vector/Hydrus-Minecraft-QA` and `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`), deduplicated against evaluation benchmarks.
   - `390` templated multi-turn portal/air-recovery rows (`build_synthetic_nether_sft.py`) — *caveat: these 390 rows were templated rather than replayed in live Paper; see Limitations below*.
2. **Frozen Held-Out 50-Question Minecraft Survival QA Benchmark (`mc-qa-heldout-50.json`):**
   - `50` freshly authored applied survival/progression questions with deterministic regex rubrics (`build_qa_heldout.py`).
   - Audited against all `895` QA prompts in SFT `train.jsonl` + dev `mc-qa-100.json`: **`0` exact matches, `0` near-duplicates (`max Jaccard = 0.444 < 0.45`)**.
   - Scoring rubrics were frozen before running model inference.
3. **Dev 100-Question Minecraft QA Diagnostic (`mc-qa-100.json`):**
   - Retained strictly as a development diagnostic (`30` rubric + `70` F1 items).

## Evaluation Contamination & Data Hygiene

- Training gameplay seeds are strictly disjoint from held-out evaluation spawn locations (`TEST_SEED_OFFSET = 1000000` for the 4-task suite; `2000001..2000006` for `portal_frame_drill` dev gating; `3000000..3000005` reserved untouched for future held-out portal testing).
- All held-out 50-QA prompts were automatically audited with both exact-match and content-token Jaccard filtering (`build_qa_heldout.py`).
- **Known Limitation:** SFT v4's 390 templated synthetic rows contained physically idealized coordinates/placements not verified in live Paper. We subsequently built a live Paper + Mineflayer verified collector (`collect_verified_portal_demos.py`) and geometry-checked `portal_frame_drill` (`smoke_portal_drill.py`) verified end-to-end on Paper 1.21.4.

## Attribution

- `Delta-Vector/Hydrus-Minecraft-QA`
- `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`
- Real gameplay environment built on [Mineflayer](https://github.com/PrismarineJS/mineflayer) (MIT) and [Paper 1.21.4](https://papermc.io).
