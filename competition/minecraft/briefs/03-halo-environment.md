# Brief 03: Halo environment

Read `competition/minecraft/README.md` and `CONTRACT.md` first, then Halo's
`agent-docs/training-methods/async-grpo/environments/custom.md` and the root `CLAUDE.md`. This brief owns
`halo_env/` and `tests/test_halo_env.py`.

## Goal

A Halo environment named `minecraft` that runs async GRPO episodes against the game service, so
gpt-oss-20b trains in Halo on our tasks. The same environment serves the eval command the competition
requires.

## Shape

- `class MinecraftEnvironment(AsyncEnvironmentBase)` in `halo_env/`, using native tool calls. It reads the
  tool schemas from `GET /v1/tools`, opens an episode on reset with `{"task", "seed"}` from the dataset
  row's context, forwards each tool call to `/v1/step`, and shows the reply's `text` as the tool result.
- Exactly one tool call per turn. A turn with several calls runs the first and tells the model the rest
  were ignored; a turn with none gets Halo's empty-turn nudge.
- `_grade_episode` returns `EpisodeGrade(objective=score["objective"], shaping=...)` from `/v1/score`, with
  shaping terms for `false_claims` and `invalid_actions`, declared in `SHAPING_COMPONENTS`.
- `_release_episode` calls `/v1/close`. `verify_backend` calls `/v1/health`, so a wrong service URL fails
  the launch, not every episode.
- The service URL comes from `environment_kwargs` (`service_url`), never hardcoded.
- A wrapper script that registers `minecraft` and runs Halo's stock `scripts/training/grpo/environmental.py`,
  as custom.md shows, and a dataset builder that writes task rows (`task`, `seed`, disjoint seed ranges for
  train and eval).
- A GRPO config for gpt-oss-20b LoRA, adapted from Halo's own gpt-oss environment recipe under
  `examples/grpo/environmental/`.

## Must

- The environment imports `mcgame.client` only. It never imports a backend.
- Check every Halo API against the code on this branch, not against docs alone or memory.
- Episodes of one GRPO group start from the same task and seed.

## Done when

- `tests/test_halo_env.py` runs a full episode of the environment against the fake backend inside the Halo
  image (`whitehalo shell -- ...`) and checks the grade.
- A short GRPO run on a rented Hopper or Blackwell node completes a few steps against the fake backend.
- `python3 -m unittest discover -s tests` passes on the host.
