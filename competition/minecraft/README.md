# Minecraft game side

This folder holds the game side of our Halo Competition entry: a game service that runs Minecraft episodes
for a model that picks high-level actions toward the Ender Dragon, behind one contract and several game
backends. Read this page, then [CONTRACT.md](CONTRACT.md), before changing anything here.

## Decisions already made

These are settled. Build on them; to change one, follow the change rule in CONTRACT.md.

- **One contract, many backends.** The model sees the same tools and the same observation text whatever
  runs the game. Backends: `fake` (built, for tests), `mineflayer` (real Java 1.21 servers), `netherite`
  (C reimplementation of 1.7.10, thousands of worlds per process). bedrock-rl's task and reward definitions
  run on Netherite; its verl trainer is not used, because training must run in Halo.
- **High-level actions.** Eleven world tools (`goto`, `explore`, `mine`, `craft`, `smelt`, `place`, `use`,
  `equip`, `attack`, `eat`, `wait`), each running to completion. No raw keys, mouse or camera.
- **Text observations.** A short fixed-order text block, about 300 words with the goal tree. No pixels.
- **An adaptive goal tree.** The model plans, closes and drops its own subgoals with `plan`, `done` and
  `drop`. Checks let the game confirm a goal; claiming an unconfirmed one is counted against the model.
- **Reward from authored milestones only**, read from monotone `stats` counters, so it cannot be farmed.
- **Batched HTTP JSON service**, standard library only, so the client runs inside the Halo image unchanged.

## Layout

| Path | Owner | What it is |
|---|---|---|
| `CONTRACT.md` | shared | The contract. Changes need the whole team |
| `mcgame/actions.py`, `observation.py`, `checks.py`, `goals.py`, `tasks.py`, `scoring.py`, `vocab.py` | shared | The contract in code |
| `mcgame/service.py`, `server.py`, `client.py`, `backend.py` | shared | Service, HTTP transport, client, backend interface and registry |
| `mcgame/backends/fake.py` | shared | Test double |
| `mcgame/backends/__init__.py` | shared | One line per backend; add yours there |
| `mcgame/backends/mineflayer.py`, `mineflayer/` | brief 01 | Mineflayer backend and its Node sidecar |
| `mcgame/backends/netherite.py`, `netherite/` | brief 02 | Netherite backend, bedrock-rl tasks |
| `halo_env/` | brief 03 | The Halo environment and training entry point |
| `deploy/` | shared | Game service image and compose file, and `run_node.sh` for a rented 8-GPU node |
| `tests/` | each owner | `test_contract.py` is shared; each backend adds its own test file |
| `briefs/` | | One task brief per parallel workstream |

## Run it

Python 3.12, no installs:

```bash
cd competition/minecraft
python3 -m unittest discover -s tests
python3 -m mcgame.server --backend fake --port 8765
```

Then, from Python:

```python
from mcgame.client import GameClient
client = GameClient("http://127.0.0.1:8765")
(first,) = client.reset([{"task": "iron_age", "seed": 0}])
print(first["system_prompt"], first["task_prompt"], first["text"], sep="\n\n")
(turn,) = client.step([{"episode_id": first["episode_id"], "tool": "mine", "args": {"block": "oak_log", "count": 3}}])
print(turn["text"])
```

## Run it on a rented GPU node

On one 8-GPU node (H100, H200, B200 or B300) with Docker and this checkout, `run_node.sh` runs the tests in the
Halo image, starts the game service, builds the dataset, starts two vLLM servers on GPUs 4-7 and the trainer on
GPUs 0-3. `smoke` stops after 3 steps; `train` runs the config's full length.

```bash
HALO_SCRATCH=/path/on/a/large/volume bash competition/minecraft/deploy/run_node.sh smoke
GAME_BACKEND=mineflayer HALO_SCRATCH=... bash competition/minecraft/deploy/run_node.sh train
```

## Rules for coding agents working here

- Stay inside the paths your brief owns. Touch a shared file only when the brief says so, and then only
  the lines it names.
- Do not change the contract on your own. If it blocks you, write down what you need and why, and stop.
- `mcgame/` stays standard library only. A backend that needs a dependency imports it inside its own
  module and says so in its brief.
- Run `python3 -m unittest discover -s tests` before every commit; it must pass.
- Never commit Minecraft jars, decompiled Mojang code, worlds, logs, credentials or files over 10 MB.
  The competition copies the repository and publishes the final code.
- Anything reused from someone else's published work (mine-ai-mcp, Mindcraft, bedrock-rl, Netherite) goes
  in `builds_on` in `competition/submission.yaml`, with its license checked first.
- The repository's competition rules are in the root `AGENTS.md` on this branch; they win over this page.
