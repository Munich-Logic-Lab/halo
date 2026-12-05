# Brief 02: Netherite backend, with bedrock-rl's tasks

Read `competition/minecraft/README.md` and `CONTRACT.md` first. They define the actions, the observation
and the rules you build against. This brief owns `mcgame/backends/netherite.py`, `netherite/` and
`tests/test_netherite.py`, plus one line in `mcgame/backends/__init__.py`.

## Goal

A backend named `netherite` that runs the contract on Netherite, a C/CUDA reimplementation of Minecraft
1.7.10 that steps thousands of worlds in one process. It is the backend for bulk rollouts: many episodes,
fast resets, the same start for the same seed.

- Netherite: https://github.com/Infatoshi/netherite
- bedrock-rl, which runs on Netherite: https://github.com/michaelbf16/bedrock-rl

## Step 1: a spike, before any backend code

Answer these from the code, not the READMEs, and write the answers to `netherite/FINDINGS` (plain text):

1. License of Netherite and of each piece of bedrock-rl you would use. Stop and report if Netherite has
   none: we cannot publish code that depends on it until that is settled.
2. Can a program read the game state as data (position, inventory, nearby blocks and entities, health),
   not just pixels? Through which interface: `libneth.so`, bedrock-rl's Python, the TCP oracle protocol?
3. Which macros exist (`mine`, `craft`, `seek`, `fight`, `portal`, `end`, ...), what each one does, and
   which of our eleven world actions they cover.
4. How to run a batch of worlds from Python and step them, and how fast that is on CPU, measured.
5. Whether bedrock-rl's task and reward definitions can be used without its verl trainer.

Then report to the team which actions map cleanly, which need building on lower-level inputs, and which
cannot be done.

## Step 2: the backend

- `class NetheriteBackend(BackendBase)`, `name = "netherite"`, mapping each world action to macros or input
  sequences, run until the action finishes or fails.
- A name table between 1.7.10 ids and the contract's 1.21 names, kept in `netherite/` as data. Items with
  no 1.7.10 form (`raw_iron`: iron ore drops itself in 1.7.10) are handled in the adapter and documented.
- Every observation field and every `stats` counter as CONTRACT.md defines them.
- Batch calls step all their worlds together; that batching is the point of this backend.
- Use bedrock-rl's world and task setup where it gives us kits, starts and verifiers; keep its trainer out.

## Rules specific to Netherite

- Netherite is built from decompiled Mojang code that must never reach a public remote. Nothing from it
  goes into this repository: no source, no jar, no build output. A build script in `netherite/` clones a
  pinned commit and builds it outside the repository, or in a Docker image built locally.
- Any dependency you add is imported only inside `mcgame/backends/netherite.py`.

## Done when

- The spike answers are in `netherite/FINDINGS` and the team has seen them.
- `python3 -m mcgame.server --backend netherite` serves the contract; `tests/test_netherite.py` passes when
  Netherite is built and skips cleanly when it is not.
- A scripted `iron_age` run succeeds, and a measured number of episode steps per second on this machine's
  CPU is in `netherite/FINDINGS`.
- `python3 -m unittest discover -s tests` passes.
