# Reproducibility & Submission Gaps (Private Draft)

This document records the exact reproducible private evaluation commands for our strongest verified result (`Base BF16` → `sft-knowledge-v4` → `grpo-v4-step6`) and all remaining gaps before any public submission.

## 1. Reproducible Evaluation Commands

All local-only paths (`/tmp/...`, `/vol/checkpoints/...`) have been parameterized out of the evaluation and mix-building entrypoints:
- `competition/minecraft/deploy/reproduce_eval.sh`
- `competition/minecraft/halo_env/verify_controlled_results.py`
- `competition/minecraft/deploy/modal_eval_qa_100.py` (defaults to `unsloth/gpt-oss-20b-BF16` and `/tmp/mc-qa-eval-results.json`)
- `competition/minecraft/halo_env/build_verified_mix_v5.py` (`--base-mix`, `--demo-dir`, `--out-dir`, `--portal-weight`)

### Zero-GPU Artifact Verification (recomputes all headline numbers from raw JSON)
```bash
bash competition/minecraft/deploy/reproduce_eval.sh --verify-local
```

### Live 4-Task Minecraft 1.21.4 Evaluation (Modal 1x H100 vLLM + 12 Paper shards, ~55 min/model)
```bash
# Base model:
bash competition/minecraft/deploy/reproduce_eval.sh \
  --suite gameplay \
  --model "unsloth/gpt-oss-20b-BF16" \
  --run-name eval-base \
  --out-dir /tmp/halo-mc-reproduce

# Trained checkpoint (once published to public HuggingFace Hub):
bash competition/minecraft/deploy/reproduce_eval.sh \
  --suite gameplay \
  --model "<PUBLIC_HF_ORG>/<PUBLIC_MODEL_REPO>" \
  --run-name eval-grpo-v4-step6 \
  --out-dir /tmp/halo-mc-reproduce
```

### Live Frozen Paraphrase-Audited 50-QA Rubric Evaluation (Modal 1x B200, ~4 min)
```bash
bash competition/minecraft/deploy/reproduce_eval.sh \
  --suite qa50 \
  --model "unsloth/gpt-oss-20b-BF16" \
  --run-name eval-base \
  --out-dir /tmp/halo-mc-reproduce
```

## 2. Remaining Gaps Before Final Submission

1. **Public artifacts not yet published (by design — awaiting explicit participant approval):**
   - Public HuggingFace model repo for `grpo-v4-step6` (and optionally `sft-knowledge-v4`).
   - Public HuggingFace dataset repo for the training mix and verified portal demos.
   - Public writeup (HuggingFace Space or Lovable) and X post (`finetune.post`), plus `final_review: true` on the public fork branch.
2. **Training seed (`result.seed: null`):**
   - HF online GRPO v4 (`6b1dc77ecc12545d6566028a`) did not pass an explicit `--seed` CLI override and inherited HuggingFace `TrainingArguments` default seed (`42`); left `null` in `competition/submission.yaml` to avoid claiming an unlogged override.
3. **Evaluation runtime & runner constraints:**
   - Full 48-episode controlled gameplay eval (`4 tasks × 6 held-out spawns × 2 repeats`) takes ~55 min/model on Modal (`1× B200 + 12 CPU shards`) rather than fitting inside a single-node 30-minute no-token rerun budget, and uses `repeats=2` rather than `3`.
   - Modal requires a Modal account/token; a single-node Docker-only Paper+vLLM runner is not yet packaged for the 48-episode suite.
4. **World seed vs spawn location:**
   - Paper `server.properties` fixes `level-seed=halo`; evaluation episodes test held-out spawn coordinates (`1000000..1000005`, `2000001..2000006`, `3000000..3000005`), not independent world seeds.
5. **Known empirical limitations to keep prominent:**
   - Overall 4-task solve rate regressed from `93.8%` (`45/48`, Base) to `89.6%` (`43/48`, `sft-knowledge-v4` and `grpo-v4-step6`), driven by `smelting` (`11/12` → `8/12` on `grpo-v4-step6`), while `iron_age` improved `83.3% → 91.7%` (`obj 0.929 → 0.968`), mutual-solve turns fell `12.0%` (`sft-knowledge-v4`: `-28.0%`), and invalid tool calls fell `5×` (`99/1789 → 19/1746`).
   - `sft-knowledge-v4` (ancestor of `grpo-v4-step6`) included 390 templated synthetic rows not replayed in live Paper.
   - `into_the_nether` from scratch remains `0/8` solved; verified live-Paper portal demos (`verified_portal_demos.jsonl`) all align along the Z axis.
   - Frozen 50-QA is a deterministic regex rubric (`+3` net vs Base: 10 gains / 7 losses; `+1` net vs `sft-knowledge-v4`), with 8 Base / 6 v2 outputs leaking an `analysis` preamble vs 0 on v4/GRPO.
