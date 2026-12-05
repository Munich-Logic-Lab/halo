# Brief 01: Mineflayer backend

Read `competition/minecraft/README.md` and `CONTRACT.md` first. They define the actions, the observation
and the rules you build against. This brief owns `mcgame/backends/mineflayer.py`, `mineflayer/` and
`tests/test_mineflayer.py`, plus one line in `mcgame/backends/__init__.py`.

## Goal

A backend named `mineflayer` that runs the contract on real Minecraft Java 1.21 servers, from a fresh world
to the dragon. It is the backend for the real-game eval and the demo, and for rollouts where fidelity
matters more than speed.

## Shape

- A Node sidecar in `mineflayer/` that owns the bots: Mineflayer, `mineflayer-pathfinder` and the plugins it
  needs. It serves a small HTTP API to the Python adapter: create a bot for an episode, run one action,
  read the observation, remove the bot.
- A Python adapter `mcgame/backends/mineflayer.py` with `class MineflayerBackend(BackendBase)`, `name =
  "mineflayer"`, that calls the sidecar with `urllib` (no new Python dependencies). Batched calls run their
  episodes concurrently, with a thread per episode or the sidecar running them in parallel.
- Game servers in Docker: Paper or vanilla 1.21.x, one container per world, started by a compose file in
  `mineflayer/`. Accepting the Minecraft EULA is the user's decision: the compose file reads it from an env
  variable and never sets it itself.

## Must

- Implement all eleven world actions with the semantics in CONTRACT.md. `mine`, `craft`, `smelt` and `goto`
  find, path and place what they need (a crafting table, a furnace) without the model doing it step by step.
- Report every observation field. `nearby_blocks` scans for the blocks that matter (logs, ores, stone,
  water, lava, obsidian, portal frames, chests, spawners), not all blocks.
- Keep the `stats` counters exactly as CONTRACT.md defines them. `obtained:<item>` counts every item added
  to the inventory, kit included; derive it from inventory increases, since Mineflayer has no such counter.
- Start an episode from the task: dimension, kit and armor through server commands (`/give`, `/item`,
  `/execute in`), the seed as the world seed or as a start position picked deterministically from it.
- Fail with a reason, never hang: each action has a timeout (default 120 s, configurable) and a timeout is
  a failed `result`.
- Isolate episodes. One bot per world is the simple default; several bots per world are fine only if they
  start far apart and cannot interfere.

## Choices left to you

- Whether to reuse skills from MIT-licensed projects such as Mindcraft (`skills.js`) or mine-ai-mcp. If you
  do, keep the license notice and add the project to `builds_on` in `competition/submission.yaml`.
- How resets work: a fresh world per episode, or a world pool reset from a copy. Measure both if unsure.
- Bots per world and worlds per host, after measuring RAM and CPU.

## Done when

- `python3 -m mcgame.server --backend mineflayer` serves the contract and `tests/test_mineflayer.py` passes
  against a running stack. The test skips cleanly when no server is reachable, so the shared test run
  still passes on a machine without Docker.
- A scripted run of `iron_age` succeeds end to end on a real server.
- `mineflayer/README` notes how to start the stack and what one episode costs in RAM, CPU and seconds.
- `python3 -m unittest discover -s tests` passes.
