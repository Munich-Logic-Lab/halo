#!/usr/bin/env bash
# Starts N Paper 1.21.4 servers and the Mineflayer sidecar WITHOUT docker, for a
# single-container job (HF Jobs). One host, so each world gets its own game port
# and RCON port; the sidecar addresses them via MC_WORLDS="host:port:rconPort,...".
#
#   start_stack.sh <world_count> <rcon_password>
#
# Environment: PAPER_VERSION (default 1.21.4), WORLD_SEED (default halo),
# WORLD_MEMORY (default 2G), SIDECAR_PORT (default 8780). Paper jars cache in
# $PAPER_CACHE_DIR (default /scratch/paper-jars). Keeps the servers in the
# foreground set: the caller traps and kills this script's pid to stop them.
set -euo pipefail

count=${1:?usage: start_stack.sh <world_count> <rcon_password>}
sidecar_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # relative to this script, not the caller
password=${2:?usage: start_stack.sh <world_count> <rcon_password>}
paper_version=${PAPER_VERSION:-1.21.4}
seed=${WORLD_SEED:-halo}
memory=${WORLD_MEMORY:-2G}
cache=${PAPER_CACHE_DIR:-/scratch/paper-jars}
mc_root=${MC_ROOT:-/scratch/paper}
mkdir -p "$cache" "$mc_root"

# ── Paper jar (cached; the v3 "fill" API names the latest build of the version) ─
# The old api.papermc.io/v2 endpoint answers 410, so the download URL comes from v3.
jar=$cache/paper-$paper_version.jar
if [ ! -s "$jar" ]; then
  url=$(curl -fsS "https://fill.papermc.io/v3/projects/paper/versions/$paper_version/builds" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["downloads"]["server:default"]["url"])') \
    || { echo "the PaperMC v3 API named no build for $paper_version" >&2; exit 1; }
  curl -fsSL -o "$jar" "$url"
fi

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

# ── N Paper servers, game port 25565+i, RCON port 25700+i ───────────────────
# RCON sits 25700+i-1: the old +10 offset collides at world 11, where 25575+10
# equals world 6's game port 25565+10-1+10, and the bind fails at startup.
world_specs=()
for i in $(seq 1 "$count"); do
  dir=$mc_root/world-$i
  game_port=$((25565 + i - 1))
  rcon_port=$((25700 + i - 1))
  mkdir -p "$dir"
  echo "eula=true" > "$dir/eula.txt"
  cat > "$dir/server.properties" <<PROPS
server-port=$game_port
online-mode=false
enable-rcon=true
rcon.port=$rcon_port
rcon.password=$password
level-seed=$seed
difficulty=normal
view-distance=6
simulation-distance=6
spawn-protection=0
max-players=64
PROPS
  if [ -f "$sidecar_dir/server-config/bukkit.yml" ]; then cp "$sidecar_dir/server-config/bukkit.yml" "$dir/bukkit.yml"; fi
  (cd "$dir" && java -Xms"$memory" -Xmx"$memory" -jar "$jar" --nogui) >> "$mc_root/world-$i.log" 2>&1 &
  pids+=($!)
done

# Wait for every game port, then flip each world's engine mode (the sidecar's
# SETUP_COMMANDS expect a started world).
for i in $(seq 1 "$count"); do
  port=$((25565 + i - 1))
  # Sixty-four JVMs share the CPU at startup, so a world can take minutes to
  # open its port: the deadline scales with the fleet, 240 s at 16, ~1000 s at 64.
  deadline=$((SECONDS + 240 + count * 12))
  until (echo >/dev/tcp/127.0.0.1/"$port") 2>/dev/null; do
    [ "$SECONDS" -lt "$deadline" ] || { echo "world $i never opened port $port" >&2; exit 1; }
    sleep 5
  done
  echo "world $i up on $port"
done

# ── Mineflayer sidecar ───────────────────────────────────────────────────────
worlds=$(python3 -c "
print(','.join(f'127.0.0.1:{25565 + i}:{25700 + i}' for i in range($count)))")
export MC_WORLDS=$worlds
export RCON_PASSWORD=$password
export BOTS_PER_WORLD=1
export FREEZE_BETWEEN_ACTIONS=true
export MC_VERSION=1.21.4
export VIEWER_PORT_BASE=3100
export VIEWER_PORTS=$count
export SIDECAR_PORT=${SIDECAR_PORT:-8780}
if [ ! -d "$sidecar_dir/node_modules" ]; then
  # A read-only mount (the job's /repo) cannot hold node_modules, so the whole
  # sidecar tree copies to writable scratch and installs there.
  if [ ! -w "$sidecar_dir" ]; then
    echo "sidecar dir $sidecar_dir is read-only; copying it to $mc_root/sidecar"
    mkdir -p "$mc_root/sidecar"
    cp -a "$sidecar_dir/." "$mc_root/sidecar/"
    sidecar_dir=$mc_root/sidecar
  fi
  echo "installing the sidecar's Node modules in $sidecar_dir"
  (cd "$sidecar_dir" && npm ci --omit=dev) >> "$mc_root/npm.log" 2>&1 || { echo "npm ci failed:"; tail -30 "$mc_root/npm.log" >&2; exit 1; }
fi
# A pool's bots and prismarine viewers together exceed Node's default ~4 GB V8 heap
# (the desktop's compose.yaml raises it the same way): the heap follows the world count,
# 256 MB per bot-and-viewer slot, 8 GB at 32 worlds and 16 GB at 64.
per_bot_heap_mb=${SIDE_CAR_HEAP_MB:-$((count * 256))}
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=$per_bot_heap_mb}"
(cd "$sidecar_dir" && node src/server.js) >> "$mc_root/sidecar.log" 2>&1 &
pids+=($!)

deadline=$((SECONDS + 120))
until curl -fsS "http://127.0.0.1:${SIDECAR_PORT:-8780}/health" >/dev/null 2>&1; do
  [ "$SECONDS" -lt "$deadline" ] || { echo "sidecar never got healthy" >&2; tail -20 "$mc_root/sidecar.log" >&2; exit 1; }
  sleep 3
done
echo "sidecar healthy: $worlds"

wait
