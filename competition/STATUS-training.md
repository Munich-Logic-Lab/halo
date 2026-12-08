# Person 3 status — GRPO training on Minecraft (2026-12-08, 12:00 CET)

Owner: chrissi. Track `ft-gpt-oss`, model `openai/gpt-oss-20b`, environment `minecraft`.
This page records the state of the training work: what was proven, what failed
and why, and what a rerun needs. It is written from the run logs, not from
memory. Numbers below cite the job that produced them.

## What worked

### The full training pipeline, end to end, on real Minecraft

Three HF Jobs runs completed `Environmental GRPO (minecraft) training
completed successfully!` with 3 optimizer steps each, on the mineflayer
backend, with live W&B telemetry:

| Job | W&B run | Steps | grad_norm | Rollouts |
| --- | --- | --- | --- | --- |
| `6b17940b` | [b2f54bf2](https://wandb.ai/munich-logic-lab/halo-minecraft/runs/b2f54bf2) | 3 | 0.83 / 0.68 / 0.68 | 72 |
| `6b17b37f` | [1096e442](https://wandb.ai/munich-logic-lab/halo-minecraft/runs/1096e442) | 3 | 0.72 / 0.71 / 0.50 | 72 |
| `6b17c3d5` | [bd106c9e](https://wandb.ai/munich-logic-lab/halo-minecraft/runs/bd106c9e) | 3 | 0.46 / 0.47 / 0.38 | 72 |

Each step trains 2.04 B LoRA parameters (r=64, alpha=128) over 24 real-game
episodes (8 prompts × 8 generations). The weight-sync parity probe passed in
every run: the engine's log-probs sit 0.001 nats from the trainer's.

### The game stack, standalone (cheap proof)

Job `6b173362` (`cpu-upgrade`, ~$0.04): 8 Paper 1.21.4 servers, the Mineflayer
sidecar, and one full episode round trip through the game contract. `STACK
OK`, exit 0. This proof runs without a GPU and costs cents.

### Eval side (unchanged, from before)

Parity baseline on the desktop 5090: 62/96 solved, mean objective 0.84
(`runs/base-mineflayer-8x3-parity__2026-12-07/`). The eval harness
(`agent/evaluate.py`) and the compare table (`agent/compare.py`) are ready for
the trained checkpoint.

## The two walls and their fixes

### Wall 1: Ray workers on HF Jobs (fixed)

HF's container reports 192–224 CPUs against a 46-vCPU quota. Ray sizes its
worker pool from the visible count, so 128 actors spawned into a slice of the
quota and either died with `EAGAIN` in `worker_pool.cc` or hung "during start"
past the 60 s register timeout.

Fixes (commit `aa9d6399` and the HF runner):

- `ray start --head --num-cpus=$RAY_NUM_CPUS` (8 or 16) before the trainer,
  then `RAY_ADDRESS=auto`.
- `RAY_worker_maximum_startup_concurrency=4`,
  `RAY_worker_register_timeout_seconds=600`, thread-pool caps
  (`RAY_num_server_call_thread=1` and friends), `OMP_NUM_THREADS=4`.
- `rollout_actor_budget`, `max_concurrent_rollouts` and
  `eval_rollout_batch_size` follow the same cap.
- A fail-loud guard (`require_pool_within_ray_cpus`) refuses a pool larger than
  the Ray cluster's CPU count, with tests.

### Wall 2: the Python path polluted the rollout server (fixed)

The runner's `export PYTHONPATH=$ROOT:...` (added for the Ray actors) leaked
into the vLLM server's environment. The server then imported `halo` from the
mounted repo instead of the image's patched site-packages, so the pickled
`ncclUniqueId` arrived as a second, different class and ctypes raised the
tautology `expected ncclUniqueId instance instead of ncclUniqueId`.

Fix (commit `2b3c6648`): the game-side `PYTHONPATH` is scoped per command
(`game_pythonpath`), and the trainer-side export happens after the server is
up. Verified by three subsequent green weight-sync inits.

## Other bugs found and fixed on the real-game path

Each of these killed one run; each fix is a commit on `chrissi`.

1. **PaperMC v2 API is gone (HTTP 410).** `start_stack.sh` now reads the v3
   "fill" API (`fill.papermc.io/v3`) for the build and the jar URL.
2. **The image ships no JVM, no Node.** The runner installs
   `openjdk-21-jre-headless` and Node 22 from NodeSource (Ubuntu's node 18 is
   under mineflayer's `>=22` floor).
3. **A read-only `/repo` cannot hold `node_modules`.** The sidecar copies itself
   to writable scratch and `npm ci`s there.
4. **The sidecar ran from the caller's directory.** `$PWD`-relative paths broke;
   it now resolves from `BASH_SOURCE`.
5. **W&B project names may not contain `/`.** The entity goes in
   `WANDB_ENTITY`; `--project_name` carries only the project.
6. **`report_to` is a list field.** Halo refuses it on the CLI; it rides the
   rewritten YAML. Appending it created a duplicate key that ruamel refuses, so
   the rewrite replaces the line.
7. **16 actors vs 8 worlds.** The sidecar answers 503 "all worlds full"; the
   world count now follows the actor pool.
8. **Sidecar RCON connections dropped under 16 bots.** `NODE_OPTIONS
   --max-old-space-size=8192` (commit in `start_stack.sh`) plus 8 actors/8
   worlds held for full runs. 16 worlds did not.
9. **The trainer refuses a non-empty output dir.** Each run writes to
   `minecraft-test-$JOB_ID`.
10. **`ls glob | wc -l` under `pipefail` kills `set -e` scripts** when the glob
    is empty. The shard count uses `find`.
11. **The merged save streams for minutes after the trainer exits 0.** The
    runner now waits (up to 10 min) for all 5 shards before judging the save.

## What is NOT achieved: the complete checkpoint in the bucket

The trainer wrote complete 42 GB merged saves to the job-local `/scratch` in
runs `6b17b37f` and `6b17c3d5` (shards confirmed in their logs). The bucket
holds only a partial: `minecraft-test-6b17940b.../checkpoint-3` has **4 of 5
shards (18.6 GB)** plus a truncated `.tmp`, because the FUSE-mounted bucket
stops committing when the container exits.

The fix is coded but unproven: after the shard wait, `hf buckets sync` uploads
the checkpoint through the Hub API, which blocks until every byte lands
(commit `d7307ea1` + the shard wait in `7cb7d7ee`). Run `6b17c3d5` died at the
old premature shard check; run `6b17d309` (the first with the full fix chain)
was cut off by HF credits running out mid-training (`NO_CREDITS`).

Per-episode training data (completions parquet) from three runs IS in the
bucket under `chrissi/halo-runs`.

## Costs and credits

- HF credits: **exhausted** (~$100–120 of $150). Jobs now auto-cancel with
  `NO_CREDITS`. Roughly $41 through the green fake-backend smoke; ~$60–80 over
  the real-game night (≈15 runs at ~$5–6 bring-up each).
- A green real-game 3-step run costs ~$30–35 on `h200x2` (1 h, of which ~45 min
  is training at 8 actors; 16 actors halve the step time but the sidecar drops
  RCON under 16 bots).
- Modal: $230 reserve, $0.81 spent. GPU functions are preemptible; Halo's docs
  put GRPO off Modal's supported path.

## What a rerun needs (HF path, ~$15 of credits)

One run, ~65 min, everything already committed at `d7307ea1`:

```bash
hf jobs run --flavor h200x2 --timeout 5h -s HF_TOKEN -s WANDB_API_KEY \
  -e RAY_NUM_CPUS=8 -e TEST_MAX_STEPS=3 -e BUCKET_DEST=chrissi/halo-runs \
  -v /tmp/hf-stage:/repo \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  bash /repo/competition/minecraft/deploy/hf_smoke.sh test
```

Expected path: 8 Paper worlds + sidecar (~4 min) → game service → vLLM on GPU 1
(~3 min) → capped Ray head → trainer 3 steps (~40 min) → merged save to
`/scratch` → shard wait → `hf buckets sync` upload (~5 min) → exit 0 with the
complete checkpoint in `chrissi/halo-runs`.

## Artifacts

- Bucket `chrissi/halo-runs`: completions parquet (3 runs), run logs, the
  partial checkpoint (4/5 shards), README.
- W&B `munich-logic-lab/halo-minecraft`: three runs with loss, grad_norm,
  `async/*` rollout metrics.
- Branch `chrissi` (pushed): the HF runner, the stack fixes, the Modal
  scaffolding (`modal_train.py`, `modal_ray_probe.py`), this page.
