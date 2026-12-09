# Mineflayer backend

Runs the game contract on real Minecraft Java servers: Paper 1.21.4 in Docker, played by
[Mineflayer](https://github.com/PrismarineJS/mineflayer) bots in a Node sidecar. The Python side is
`mcgame/backends/mineflayer.py`, which only forwards the backend calls to the sidecar's HTTP API.

```
GameService ── MineflayerBackend (urllib, a thread per episode) ── HTTP :8780 ── sidecar (Node, one bot per episode)
                                                                                    ├── game protocol :25565 ── Paper world
                                                                                    └── RCON :25575 (start, kills, items)
```

## Start the stack

You need Docker with Compose. Accepting the [Minecraft EULA](https://aka.ms/MinecraftEULA) is your decision:
the compose file reads it from `MINECRAFT_EULA` and never sets it. Put both settings in a `.env` here
(gitignored):

```bash
cd competition/minecraft/mineflayer
printf 'MINECRAFT_EULA=TRUE\nRCON_PASSWORD=%s\n' "$(openssl rand -hex 16)" > .env
docker compose --env-file .env up -d --build
curl localhost:8780/health
```

The first start downloads the Paper jar and takes about a minute. The world is generated fresh in a Docker
volume; `docker compose --env-file .env down -v` throws it away. Then serve the contract:

```bash
cd competition/minecraft
python3 -m mcgame.server --backend mineflayer --port 8765
python3 -m mcgame.server --backend mineflayer --option url=http://other-host:8780 --option action_timeout=180
```

| Setting | Where | Default | Meaning |
|---|---|---|---|
| `WORLDS` | compose env | 1 | Paper servers, each its own world |
| `BOTS_PER_WORLD` | compose env | 1 | Episodes one world runs at once, each with a different seed |
| `FREEZE_BETWEEN_ACTIONS` | compose env | `true` | The world runs only during actions (`/tick freeze`); needs one bot per world |
| `WORLD_MEMORY` | compose env | 2G | Java heap of each server |
| `WORLD_SEED` | compose env | `halo` | World seed shared by every world |
| `SIDECAR_PORT` | compose env | 8780 | Host port of the sidecar |
| `url` | backend option | `http://127.0.0.1:8780` | Where the sidecar is |
| `action_timeout` | backend option | 120 | Seconds an action may run; `wait` and `smelt` get their game time on top |

A batch can hold at most `WORLDS × BOTS_PER_WORLD` episodes, and at most `WORLDS` of one seed: a seed always
starts on the same spot, so a world holds one live episode per seed, and one in the end. A GRPO group of 8 needs
8 worlds. A request no world can take gets a 503, which the backend raises.

## How an episode runs

- **Start.** A new bot (a new offline player, so an empty inventory) joins the least busy world. The seed picks a
  column on a grid 4096 blocks apart; the sidecar looks down that column and a fixed spiral around it for the
  first dry place to stand, and tries the seed's next column over open ocean. The same seed always starts at
  the same spot, in the overworld, at the world's current time. The world is then frozen (`/tick freeze`) and
  runs only while an action runs, so nothing happens while the model thinks; `game_time` counts the game
  seconds that passed.
- **Actions.** Each of the eleven world actions runs to completion or fails with a reason, inside its budget. A
  timeout or a death is a failed result. An action stops early, as `interrupted: <what happened>`, when the bot
  takes damage (in a fight, only when health falls to 6), its air falls below 10, lava appears within 3 blocks,
  or a hostile mob that was not already near comes within 8 blocks. `mine` walks to the nearest matching block (the deepslate form and
  aliases such as `log` or `cobblestone` count), needs a tool that can harvest it, and collects the drops.
  `craft` and `smelt` use a crafting table or furnace within 32 blocks, or place one from the inventory.
- **Counters.** `obtained:<item>` adds every increase of an item's total between settled inventories (armor,
  offhand included). `killed:<entity>` reads a vanilla kill scoreboard (`minecraft.killed:*`), so
  melee and arrows count alike. `entered:<dimension>` is set on every spawn, and `deaths` on every death.
- **Close.** The bot leaves; the world keeps what it changed.

Crafting and smelting check the recipe, the ingredients, the fuel and the station against the bot's real
inventory, then move the items with `clear` and `give`. Mineflayer's own window clicks do not wait for the
server's state ids, so on Paper 1.21.4 a resync mid-craft drops later clicks on the wrong stack and loses
items. The inventory that results is the one a real craft leaves, and a furnace run still takes 10 s per item.

## Cost

Measured on one desktop (12 cores, 16 GB), one world with one bot, during the scripted `iron_age` game below:

| | Memory | CPU, mean | CPU, peak |
|---|---|---|---|
| Paper server | 2.6 GiB resident (2 GB heap) | 6% of a core | 22% of a core |
| Sidecar | 190 MiB | 14% of a core | about 1 core, while pathing |

An episode start took 3 to 12 s (12 s when new chunks generate far out). The scripted `iron_age` took 247 s for
11 turns: about 22 s a turn, most of it walking and digging. Several worlds, or several bots per world, are not
measured yet; one world per 2 to 3 GB of RAM is the planning number until they are.

## Tests

```bash
cd competition/minecraft
python3 -m unittest tests.test_mineflayer                       # adapter tests; live tests skip without the stack
MINEFLAYER_SCRIPTED=1 python3 -m unittest tests.test_mineflayer.ScriptedIronAgeTests
```

The scripted game reads each observation and plays `iron_age` from nothing, starting over once after a death;
`MINEFLAYER_SEED` picks its seed (default 1). It plays at the world's current time of day, so a run that starts
at dusk can lose the whole game to mobs.

## Limits

- Worlds are reused: an episode that replays a seed finds the terrain an earlier one changed (felled trees,
  mined ore). Different seeds start at least 4096 blocks apart and do not meet.
- Time of day and weather are per world, shared by its bots. An episode that starts alone in its world sets the
  time to morning; one that joins a world with live episodes keeps that world's time.
- `dragon_fight` kills the one dragon of a world's end; later episodes there find it dead. Start a fresh
  stack (`down -v`) between dragon fights.
- `use ender_eye` with no position throws the eye and reports the direction it flew; with a portal frame
  within 16 blocks it fills the frame instead.
- The scan radius for `nearby_blocks` and `nearby_entities` is 32 blocks; `mine` and `goto` search 48.
