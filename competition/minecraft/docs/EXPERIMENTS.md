# From empty hands to the Nether

Munich Logic Lab · White Circle Halo Competition · ft-gpt-oss

Can a text-only agent start with an empty inventory and reach the Nether in one uninterrupted game? **That remains open.** Our best evidence concerns two parts of the journey. V5 uses fewer actions on successful survival tasks. It can also build, light and cross a portal on unfamiliar terrain when given the materials. We have no verified V5 run connecting the two.

## What changed our understanding

1. **The environment could defeat a good action.** The server freezes between decisions. A low-air interrupt originally stopped even the next action to swim up. Among 15 failed base episodes in smelting and iron, 13 showed repeated interruptions. Commit `9563693a` made the interrupt fire when air crosses the threshold. Compare policies on the same side of this fix. [Air diagnosis, regression test and warm start](../WARMSTART.md) · [Why we used Paper and Mineflayer](../netherite/FINDINGS)
2. **Reward growth alone was inconclusive.** The early 64-environment online GRPO campaign logged 696 episodes and 29 optimizer steps. The task mix changed over time. Iron successes appeared at steps 3 and 18 without a clear trend. This was a separate run from the selected SFT checkpoint. [Training record](../runs/modal-grpo-train-64env-29steps__2026-12-09/summary.json)
3. **Changing the goal changed the behavior.** With the iron pickaxe as the explicit goal, the early fixed-game base solved 21/24 and SFT v2 solved 21/22 completed attempts. With Nether entry as the goal, the same study saw 0/24 and 0/23 entries. A separate [V3 study](../runs/sft-knowledge-v3-nether__2026-12-11/README.md) saw 0/8 scored entries despite attempts to cast obsidian. Its trace analysis includes retries. The older eight-run base used 14 tools and lacked `scan`. Do not pair it with the current 15-tool agent.
4. **Knowledge and control came apart.** V4 and GRPO step 6 scored higher on the frozen knowledge rubric but each lost two survival solves overall. GRPO improved iron while smelting fell. The [earlier 100-question study](../runs/sft-knowledge-qa-100__2026-12-11/README.md) and [50-question test](../runs/mc-qa-heldout-50/) have different questions and denominators.
5. **Practice changed the opening move.** A scripted collector executed 18 successful builds on live Paper across 14 biomes. We held out two. Each training build contained 17 decisions. V5 used the same 272 distinct portal examples either once or four times. At temperature 1, the 1× model opened with cobblestone in 0/12 development attempts and the 4× model in 8/12. Entries rose from 0/12 to 5/12. Increasing exposure also increased dataset size and training steps. We cannot isolate a single cause. [Data recipe](../halo_env/build_verified_mix_v5.py) · [Counts and hashes](../runs/verified-portal-demos-2026-12-13/mix_v5_4x_stats.json) · [Development results](../runs/dev-portal-baseline-2026-12-13/)
6. **Recovery is the visible bottleneck.** In the fresh greedy comparison, all three V5 misses hit leaves at turn 12 above the second pillar. In all three successes the same placement worked, followed by entry on turn 17. All demonstrations faced the same way. A useful next experiment would collect verified builds with rotated frames, blocked corners and recovery on new training locations, reserving untouched locations for evaluation.

## Which numbers go together

All four models below used the same four goals. Each task had six spawn locations and two attempts per location. [Episode records](../runs/controlled-eval-2026-12-13/) · [Parity and retries](submission-drafts/BASELINE_PARITY_AUDIT.md)

| Model | Wood | Stone | Smelt | Iron | All | Deaths | QA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 | 12 | 12 | 11 | 10 | 45/48 | 1 | 31/50 |
| Knowledge V4 | 12 | 12 | 10 | 9 | 43/48 | 3 | 33/50 |
| GRPO V4 step 6 | 12 | 12 | 8 | 11 | 43/48 | 5 | 34/50 |
| Verified V5 4× | 12 | 12 | 11 | 10 | 45/48 | 4 | 30/50 |

On 43 shared successes, first completed runs took 1,470 base versus 1,260 V5 game turns, a 14.3% reduction. Across all 48 attempts invalid actions fell from 97 to 27. Substituting automatically returned retries changes the turn totals to 1,474 and 1,261 and invalid counts to 99 and 27. Solve counts are unchanged. Use game turns, since several log events can share a turn.

| Portal construction with supplies | Base | V5 4× | Interpretation |
|---|---:|---:|---|
| [Frozen comparison](../runs/final-portal-test-2026-12-13/paired_report.json), T=1 | 0/11 | 2/11 | Six locations twice. Base connection failed at 3000003 repeat 1. V5 overall 2/12. |
| Development, T=0 | — | 10/12 | Reused development locations. This informed decoding selection. |
| [Fresh confirmation](../runs/greedy-portal-confirm-2026-12-13/paired_report.json), T=0 | 0/4 | 2/4 | Six locations once. Two baseline runs interrupted at budget limit. V5 overall 3/6. |

The kit contained 12 obsidian, 16 cobblestone and flint and steel. Entry required a server-confirmed dimension change. The world seed was fixed to `halo`. Different locations at different temperatures prevent a clean estimate of the effect of decoding on the held-out tests. None of these ratios measures end-to-end survival.

## Replays and evidence

- [Empty inventory to iron](../project-page/assets/survival.mp4) · [Same spawn, base](../project-page/assets/base-survival.mp4) · plains 1000002 repeat 1. V5 recovers after trying to mine iron too early. It finishes in 35 turns versus 94 in this example. The recordings play at 8× and 24× respectively.
- [Frozen ocean to Nether Wastes](../project-page/assets/ice.mp4) · [Base](../project-page/assets/base-ice.mp4) · [Jungle to Soul Sand Valley](../project-page/assets/jungle.mp4) · [Base](../project-page/assets/base-jungle.mp4). These are the two successful frozen portal attempts. [Server receipts and actions](submission-drafts/FINAL_PORTAL_EVIDENCE_SCRUBBED.md)
- [Crimson Forest](../project-page/assets/crimson.mp4) is a greedy follow-up at 4000001. The baseline was interrupted here. This clip is outside the matched four.
- [Website data](../project-page/results.json) includes the turn-level records. The website explains observed decisions. Timing is approximate at two frames per second.

## Reproduction

The final model descends from `unsloth/gpt-oss-20b-BF16` via the team's merged gameplay SFT v2 checkpoint. Halo trained V5 on a B200 for one epoch with LoRA rank 64, alpha 128, seed 42, learning rate 0.00002. The 4,007 rows comprise 2,204 gameplay, 715 QA and 1,088 portal actions with repetition. The merged step-246 checkpoint served through vLLM on H100 with three recent observations and zero extra history turns. [Recipe](../halo_env/configs/gptoss-20b-minecraft-sft-warmstart.yaml) · [Environment](../CONTRACT.md) · [Verifier](../halo_env/verify_controlled_results.py)

Run from the repository root without a GPU to compare the archived reports and website.

```bash
bash competition/minecraft/deploy/reproduce_eval.sh --verify-local
python3 -m unittest competition/minecraft/tests/test_verify_controlled_results.py
```
