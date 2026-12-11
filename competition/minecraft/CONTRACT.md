# Game contract

This page is the contract between the model, the game service and every game backend. Code that crosses it
follows it exactly. To change it, change this page, the code in `mcgame/` and `tests/test_contract.py` in one
commit, and tell the team, because every backend and the Halo environment depend on it.

## Layers

```
model (gpt-oss-20b in Halo, or any API model for data generation)
   │  one tool call per turn, OpenAI function-call format
Halo environment (halo_env/)        calls the service over HTTP with mcgame.client.GameClient
   │  POST /v1/reset, /v1/step, /v1/score, /v1/close
game service (mcgame/service.py)    goal tree, scoring, validation; never touches the game itself
   │  BackendBase.reset / step / close, batched
backend                             fake | mineflayer | netherite (bedrock-rl's tasks run on netherite)
```

The service owns everything that is the same for every backend: parsing tool calls, the goal tree, checks,
milestones and the reward. A backend only runs world actions and reports state.

## Names

Every item, block, entity and dimension name is a Minecraft 1.21 resource id without `minecraft:`:
`oak_log`, `iron_ingot`, `ender_dragon`. Dimensions are `overworld`, `nether` and `end`. A backend on
another version (Netherite is 1.7.10) translates its own names at its boundary, in both directions.

## Actions

The model calls one tool per turn. `mcgame/actions.py` holds the schemas (`TOOL_SCHEMAS`), which are the
authority on argument names, types and defaults.

| Tool | Arguments | What the backend does |
|---|---|---|
| `goto` | `x, y, z`, or `target` | Walk to the coordinates, or to the nearest block or entity named `target` |
| `explore` | `direction?`, `distance=64` | Walk about `distance` blocks to find new terrain |
| `mine` | `block`, `count=1` | Find, reach and break `count` blocks, collecting the drops |
| `craft` | `item`, `count=1` | Craft at least `count` of `item`, using or placing a crafting table if needed |
| `smelt` | `item`, `count=1`, `fuel?` | Make `count` of the output `item` in a furnace, placing one if needed |
| `place` | `block`, `x, y, z?` | Place a block there, or next to the player |
| `use` | `item`, `x, y, z?` or `target?` | Use an item on the block at `x, y, z`, on the nearest block or entity named `target` (a block first, as `goto` does; an empty bucket takes only a source of water or lava), or in the air: flint and steel, eye of ender, bucket, bed |
| `equip` | `item`, `slot=hand` | Move an item to hand, offhand, head, chest, legs or feet |
| `attack` | `target`, `count=1` | Fight the nearest `target` entities until `count` die or the fight is lost |
| `eat` | `item?` | Eat that food, or the best food held |
| `wait` | `seconds` (1 to 600) | Stand still |
| `plan` | `parent`, `subgoals` | Goal tree only, handled by the service |
| `done` | `goal` | Goal tree only |
| `drop` | `goal`, `reason` | Goal tree only |

Rules for a backend:

- An action runs to completion or failure before the step returns. A backend may cap its run time and
  report a timeout as a failure.
- An action stops early when something happens that a player would react to: taking damage (in a fight,
  only health falling low), air running low, lava appearing close, or a hostile mob coming close. The
  result is failed, starts with `interrupted:` and says what happened (`interrupted: a zombie came within 7
  blocks`); the model decides what to do next.
- A backend carries out what the model asked and reports what happened. It never makes a play decision for
  the model, such as avoiding a risky block or fleeing on its own: those are what training is for.
- An action the model got wrong (no such block nearby, missing ingredients, wrong tool) is a failed
  `result` with a reason the model can act on, never an exception. A backend raises only for its own faults.
- If a backend cannot do an action at all, it returns a failed `result` that says so. It never pretends.

## Observation

`mcgame/observation.py` defines it. Every backend fills every field; `biome` may be `None` and `craftable` empty.

| Field | Meaning |
|---|---|
| `result` | `ok` and a one-line `message` about the last action |
| `position`, `dimension`, `time_of_day` | Integer block position, dimension, `day` or `night` |
| `health`, `food`, `air` | 0 to 20; `air` drops only under water |
| `game_time` | Game seconds since the episode began. A backend runs the world only while an action runs, so the model's thinking never passes in the game |
| `held`, `armor` | Item in hand, and slot to item for armor |
| `inventory` | Item to count |
| `nearby_blocks` | Block to distance of its nearest instance within the backend's scan radius. Report the blocks that matter for progress (logs, ores, stone, water, lava, obsidian, portals, chests, spawners), not every block |
| `nearby_entities` | Name, distance and whether it is hostile |
| `stats` | Counters that only grow, listed below |
| `craftable` | Optional. Items the inventory can craft right now, as the recipe book shows them; empty if the backend cannot list them, and then the line is not rendered |

`stats` must hold at least:

| Counter | Meaning |
|---|---|
| `obtained:<item>` | Total ever added to the inventory, from pickups, crafting or smelting |
| `killed:<entity>` | Kills by the player |
| `entered:<dimension>` | `1` once the player has been there; the overworld from the start |
| `deaths` | Player deaths |

Milestones and checks read these counters, so a backend that skips one breaks the reward silently. The
service renders the observation as text with `render_observation`, about 300 words at most with the goal
tree. The model never sees the raw dict.

## Goal tree

The root goal `g` is the task. The model adds subgoals with `plan`; ids extend the parent's id (`g.1`,
`g.1.2`). A subgoal may carry a check (`mcgame/checks.py`):

```json
{"has": {"iron_ingot": 3}}
{"dimension": "nether"}
{"stat": {"obtained:blaze_rod": 6}}
{"all": [...]}  {"any": [...]}
```

A goal with a check closes as soon as an observation satisfies it. `done` on a goal whose check fails is a
false claim: it is counted and the goal stays open. `done` on a goal without a check closes it unverified.
`drop` abandons a goal so the model can plan another way, which is how the tree adapts during play. The tree
is capped at 64 goals and 6 levels.

## Tasks and reward

`mcgame/tasks.py` defines the tasks. Every episode starts as a new player does: in the overworld at the seed's
spawn, with nothing, at whatever time the world is at. Tasks differ only in their root goal and their budget of
game time (5 minutes for `wood_age` up to 4 hours for `beat_the_game`); a turn cap well above that bounds an
episode's tokens. The tasks are
`wood_age`, `stone_age`, `smelting`, `iron_age`, `into_the_nether`, `blaze_hunt`, `pearl_hunt`, `find_the_end`
and `beat_the_game`, which ends with the dragon dead. A start can be unlucky (no tree in sight, nightfall); over
many seeds that averages out, and a human faces it too.

Two drills train only and never enter an eval: `smelting_drill` and `iron_drill` carry the goal text of
`smelting` and `iron_age` but start with a kit (a stone pickaxe, a furnace and coal; `iron_drill` adds a crafting
table and two sticks), so a rollout spends its turns on finding and smelting iron. The kit is held, not obtained:
`obtained:` counts only what the player gains after the start, and a drill's milestones are the stages its kit
leaves (`raw_iron`, `iron_ingots`, and `iron_pickaxe` for `iron_drill`). Every other task starts with nothing.

Each task has authored milestones with weights. The episode's `objective` is the reached weight over the
total, in [0, 1], and 1 once the root check holds. Only authored milestones count: the model's own subgoals
earn nothing, so easy self-made goals cannot farm reward. The score also reports `false_claims`,
`invalid_actions` and `deaths` for the Halo environment to turn into penalties.

The same seed gives the same start position wherever the backend can make it so.

## HTTP API

`mcgame/server.py` serves the service; `mcgame/client.py` calls it. All endpoints take and return JSON
and are batched.

| Endpoint | Body | Reply, one entry per item in order |
|---|---|---|
| `GET /v1/health` | | `{"ok", "backend"}` |
| `GET /v1/tools` | | The tool schemas |
| `POST /v1/reset` | `{"episodes": [{"task", "seed"}]}` | `episode_id`, `system_prompt`, `task_prompt`, and every `step` field |
| `POST /v1/step` | `{"steps": [{"episode_id", "tool", "args"}]}` | `episode_id`, `text`, `observation`, `goals`, `turns`, `done`, `action_valid`, `objective`, `score` |
| `POST /v1/score` | `{"episode_ids": [...]}` | `task`, `objective`, `root_reached`, `milestones_reached`, `false_claims`, `invalid_actions`, `deaths`, `turns` |
| `POST /v1/close` | `{"episode_ids": [...]}` | The final scores; frees the backend's resources |

`action_valid` is false when the call never reached the game (unknown tool, bad argument, a goal action the tree
refuses); the Halo environment books that as a tool error. `score` is the running score, the same as `/v1/score`.
An episode is `done` when the root check holds, its game time reaches the task's budget, or the turn cap is
reached. A step on a done or unknown
episode returns 404. A batch names each episode at most once.
