# Into the Nether

Munich Logic Lab · `ft-gpt-oss` · `openai/gpt-oss-20b` · Modal · OpenRouter

Team lead: @PanchoK50

Public fork branch: main

[Writeup and replays](https://huggingface.co/spaces/munichlogiclab/into-the-nether) · [Model](https://huggingface.co/munichlogiclab/halo-minecraft-gpt-oss-20b-sft-v5) · [Dataset](https://huggingface.co/datasets/munichlogiclab/halo-minecraft-sft-v5) · [Evidence](minecraft/docs/EXPERIMENTS.md)

## What changed

We gave GPT-OSS-20B a text interface to Paper 1.21.4 through Mineflayer. We used Halo to fine-tune the gameplay warm start on survival actions, questions and verified portal demonstrations. Repeating the portal examples four times encouraged the agent to place a support and use its coordinates to build a frame.

## Results and limitations

Both models solved 45/48 survival tasks from empty inventories. On 43 shared successes, V5 needed 1,260 turns versus 1,470 for the original BF16 model. Across the 48 first-completed runs invalid actions fell from 97 to 27. Automatic retries changed the returned totals to 1,474 versus 1,261 turns and 99 versus 27 invalid actions. Deaths rose from 1 to 4 and knowledge scores fell from 31/50 to 30/50.

With portal materials supplied, V5 entered the Nether in 2/11 matched Modal tests versus 0/11 for the base (one baseline connection failed; V5 scored 2/12 overall). An independent 3-repeat HuggingFace Jobs confirmation on 1× RTX PRO 6000 (`3000000..3000005` × 3, 42/42 verified videos) yielded 5/17 versus 0/17 matched verified entries (5/18 V5 overall; one Base timeout at `3000000:r0` excluded). A separate greedy follow-up had 2/4 versus 0/4 matched entries and 3/6 V5 entries overall (two baseline runs interrupted). From an empty inventory (`into_the_nether`, `5000000..5000002`, 300-turn cap), neither model entered the Nether (0/3 vs 0/3; mean objective 0.3694 vs 0.4144). The fixed world seed, small samples and uniform demonstration orientation limit generalization.

## Reproduce

From the repository root, audit the records with `bash competition/minecraft/deploy/reproduce_eval.sh --verify-local`. Live games require a Linux host with GPU-enabled Docker and acceptance of the Minecraft EULA. Run once per model with different run names. The default is V5. Set `MODEL=unsloth/gpt-oss-20b-BF16` and `RUN=halo-base` for the baseline.

```bash
bash competition/minecraft/deploy/reproduce_eval.sh --backend local --suite portal --model "${MODEL:-munichlogiclab/halo-minecraft-gpt-oss-20b-sft-v5}" --run-name "${RUN:-halo-portal}" --out-dir /tmp/halo-mc-reproduce
```

[Training and sources](minecraft/docs/REPRODUCE.md) covers the SFT v2 adapter, Halo recipe, upstream OpenAI and Unsloth models, Paper, Mineflayer and the Hydrus and Aiwensile2 QA sources.

## Acknowledgment

- Rules read and accepted by: @oreoleo4103, 2026-12-04
- Rules read and accepted by: @PanchoK50, 2026-12-05
- Rules read and accepted by: @chrissiwaffler, 2026-12-06
