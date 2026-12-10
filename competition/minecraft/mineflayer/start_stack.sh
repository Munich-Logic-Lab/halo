#!/usr/bin/env bash
# Starts N Paper 1.21.4 servers and the Mineflayer sidecar WITHOUT docker, for a
# single-container job (HF Jobs). One host, so each world gets its own game port
# and RCON port; the sidecar addresses them via MC_WORLDS="host:port:rconPort,...".
#
#   start_stack.sh <world_count> <rcon_password>
#
# PAPER_SEED names a folder prepared offline for hosts that cannot reach Paper's or
# Mojang's servers: paper.jar and the cache/, libraries/ and versions/ its first run
# writes (java -Dpaperclip.patchonly=true -jar paper.jar). Each world links them and
# starts with no download.
#
# Environment: PAPER_VERSION (default 1.21.4), WORLD_SEED (default halo),
# WORLD_MEMORY (default 2G), SIDECAR_PORT (default 8780), SIDECARS (default 1):
# the worlds split over that many sidecars on SIDECAR_PORT, SIDECAR_PORT+1, ... Paper jars cache in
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
paper_seed=${PAPER_SEED:-}
if [ -n "$paper_seed" ]; then
  jar=$paper_seed/paper.jar
  for part in paper.jar cache libraries versions; do
    [ -e "$paper_seed/$part" ] || { echo "PAPER_SEED $paper_seed has no $part" >&2; exit 1; }
  done
elif [ ! -s "$jar" ]; then
  url=$(curl -fsS "https://fill.papermc.io/v3/projects/paper/versions/$paper_version/builds" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["downloads"]["server:default"]["url"])') \
    || { echo "the PaperMC v3 API named no build for $paper_version" >&2; exit 1; }
  curl -fsSL -o "$jar" "$url"
fi

pids=()
cleanup() {
  # A sidecar runs under a restart loop: its node child goes first, while the loop sleeps before a restart.
  for pid in "${pids[@]:-}"; do pkill -P "$pid" 2>/dev/null || true; kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

# ── N Paper servers, game port 25565+i, RCON port 25700+i ───────────────────
# allow-flight: between actions the player hangs where the action left it (episode.js pausePlayer), and Paper
# kicks a survival player that floats 80 ticks as flying unless the server allows flight.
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
allow-flight=true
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
  if [ -n "$paper_seed" ]; then
    for part in cache libraries versions; do ln -sfn "$paper_seed/$part" "$dir/$part"; done
  fi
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
export RCON_PASSWORD=$password
export BOTS_PER_WORLD=1
export FREEZE_BETWEEN_ACTIONS=true
export MC_VERSION=1.21.4
base_port=${SIDECAR_PORT:-8780}
sidecars=${SIDECARS:-1}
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
# A sidecar is one Node process and runs all its bots on one thread: at 64 worlds a single
# sidecar sat at a full core while the machine idled and actions timed out, so a large
# fleet splits world i to sidecar i % SIDECARS. Its bots and prismarine viewers together
# exceed Node's default ~4 GB V8 heap (the desktop's compose.yaml raises it the same way):
# the heap follows the sidecar's world count, 256 MB per bot-and-viewer slot, and never
# goes under 4 GB, since one bot alone took a two-world sidecar past 1 GB. A sidecar that
# dies anyway restarts: the bots it held are gone, and its worlds take new episodes.
group_size=$(( (count + sidecars - 1) / sidecars ))
for ((s = 0; s < sidecars; s++)); do
  group=$(python3 -c "
print(','.join(f'127.0.0.1:{25565 + i}:{25700 + i}' for i in range($count) if i % $sidecars == $s))")
  log=$mc_root/sidecar.log
  [ "$s" = 0 ] || log=$mc_root/sidecar-$s.log
  heap_mb=${SIDE_CAR_HEAP_MB:-$(( group_size * 256 > 4096 ? group_size * 256 : 4096 ))}
  (cd "$sidecar_dir" && while true; do
     MC_WORLDS=$group SIDECAR_PORT=$((base_port + s)) \
       VIEWER_PORT_BASE=$((3100 + s * group_size)) VIEWER_PORTS=$group_size \
       NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=$heap_mb}" node src/server.js || true
     echo "sidecar $s exited at $(date -u +%T); restarting"
     sleep 2
   done) >> "$log" 2>&1 &
  pids+=($!)
done

deadline=$((SECONDS + 120))
for ((s = 0; s < sidecars; s++)); do
  until curl -fsS "http://127.0.0.1:$((base_port + s))/health" >/dev/null 2>&1; do
    [ "$SECONDS" -lt "$deadline" ] || { echo "sidecar $s never got healthy" >&2; tail -20 "$mc_root/sidecar.log" >&2; exit 1; }
    sleep 3
  done
done
echo "$sidecars sidecar(s) healthy: $worlds"

wait
