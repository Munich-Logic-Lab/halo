# Reproducing the Minecraft study

[Research page](https://huggingface.co/spaces/munichlogiclab/into-the-nether) · [Weights](https://huggingface.co/munichlogiclab/halo-minecraft-gpt-oss-20b-sft-v5) · [Data](https://huggingface.co/datasets/munichlogiclab/halo-minecraft-sft-v5) · [Results and conditions](EXPERIMENTS.md)

From the repository root, `bash competition/minecraft/deploy/reproduce_eval.sh --verify-local` checks the recorded outcomes without a GPU. It verifies the first-completed comparison, missing episodes, QA scores and website data. This does not start a new game.

## Live comparison

The original evaluation used Modal H100 inference with CPU Paper shards. For one-node evaluation use GPU-enabled Docker on Linux, at least 48 GB of VRAM, 60 GB of scratch space per downloaded model and about 3 GB of RAM per shard. The local backend builds a game image and uses Halo’s public vLLM image. Starting the game server accepts the [Minecraft EULA](https://aka.ms/MinecraftEULA). Use a dedicated machine with port 8000 free. Append `--dry-run` to preview a command.

```bash
bash competition/minecraft/deploy/reproduce_eval.sh --backend local --suite portal \
  --model unsloth/gpt-oss-20b-BF16 --run-name eval-base --out-dir /tmp/halo-mc-reproduce
bash competition/minecraft/deploy/reproduce_eval.sh --backend local --suite portal \
  --model munichlogiclab/halo-minecraft-gpt-oss-20b-sft-v5 --run-name eval-v5 --out-dir /tmp/halo-mc-reproduce
```

Each model gets the same 12 task keys. Inspect the per-run `episodes.json` and `summary.json`. Compare completed pairs on task, spawn and repeat. Keep any missing baseline out of both denominators. A fresh run may return all 12 pairs. Use `--suite gameplay` for the four survival tasks. Use `--backend modal` to run with a configured Modal workspace. The separate `qa50` suite requires Modal. Remote runs incur charges.

## Reproduce the final SFT stage

The merged inference weights already include the adaptation. For training, download the earlier SFT v2 adapter and the verified V5 dataset using the Hugging Face CLI. Use an isolated Modal workspace to avoid name collisions. The following commands include a CPU merge and paid single-B200 training. The CPU merge materializes the base for V5 under `/vol/checkpoints/sft-v2-merged` on the training volume.

```bash
hf download munichlogiclab/halo-minecraft-gpt-oss-20b-sft-v5 --include 'warmstart/*' --local-dir /tmp/halo-v5-init
hf download munichlogiclab/halo-minecraft-sft-v5 --repo-type dataset --local-dir /tmp/mc-sft-verified-mix-v5-4x
export MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run competition/minecraft/deploy/modal_sft.py --merge-adapter /tmp/halo-v5-init/warmstart --run sft-v2-merged
modal run competition/minecraft/deploy/modal_sft.py --dataset /tmp/mc-sft-verified-mix-v5-4x \
  --run sft-verified-v5-4x --gpus 1 --base /vol/checkpoints/sft-v2-merged \
  --overrides "--learning_rate=2e-5 --seed=42 --num_train_epochs=1 --report_to=none"
```

The dataset's `source/` contains the exact precursor mix and verified demonstrations. Use the [dataset card](https://huggingface.co/datasets/munichlogiclab/halo-minecraft-sft-v5) to rebuild the final split files. The initial adapter is provided directly. Earlier SFT v2 training is documented in [WARMSTART.md](../WARMSTART.md).

## Sources

The model descends from OpenAI GPT-OSS-20B through Unsloth’s BF16 conversion. Paper 1.21.4 build 232 provides live worlds. Mineflayer and its plugins execute actions. Versions are pinned in the [Node lockfile](../mineflayer/package-lock.json). The QA sources are [Delta-Vector/Hydrus-Minecraft-QA](https://huggingface.co/datasets/Delta-Vector/Hydrus-Minecraft-QA) and [Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset](https://huggingface.co/datasets/Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset). Retain source terms, including [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) for Aiwensile2 material. All seven replays are recordings. The cover is an AI illustration. The project page bundles Geist and Instrument Serif with their OFL notices.
