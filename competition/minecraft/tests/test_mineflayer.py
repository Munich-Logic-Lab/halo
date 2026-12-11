"""Tests for the Mineflayer backend.

The adapter tests run everywhere, against a stub sidecar. The live tests need the stack of `mineflayer/`
running and skip cleanly without it; the scripted `iron_age` game also needs MINEFLAYER_SCRIPTED=1, since it
plays several minutes of real Minecraft, and the tests that shape terrain need MINEFLAYER_RCON, the
host:port:password of the one world the sidecar plays in.

    cd competition/minecraft && python3 -m unittest tests.test_mineflayer
    MINEFLAYER_SCRIPTED=1 python3 -m unittest tests.test_mineflayer.ScriptedIronAgeTests
"""

import json
import logging
import os
import socket
import struct
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mcgame.actions import parse_action
from mcgame.backend import EpisodeStart
from mcgame.backends.mineflayer import MineflayerBackend, MineflayerError
from mcgame.observation import Observation
from mcgame.service import GameService
from mcgame.tasks import get_task

logger = logging.getLogger(__name__)

SIDECAR_URL = os.environ.get("MINEFLAYER_URL", "http://127.0.0.1:8780")
RCON = os.environ.get("MINEFLAYER_RCON", "")

_OBSERVATION = {
    "result": {"ok": True, "message": "started task into_the_nether"},
    "position": [10, 64, -3],
    "dimension": "overworld",
    "time_of_day": "day",
    "health": 20,
    "food": 20,
    "air": 20,
    "game_time": 0.0,
    "held": None,
    "armor": {},
    "inventory": {},
    "nearby_blocks": {"stone": 3.0},
    "nearby_entities": [{"name": "zombie", "distance": 9.5, "hostile": True}],
    "stats": {"entered:overworld": 1, "deaths": 0},
    "biome": None,
}


class _StubSidecar(BaseHTTPRequestHandler):
    """Records every request and answers like the sidecar; an `act` for episode `broken` gets a 500."""

    requests: list[tuple[str, str, dict | None]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(("POST", self.path, body))
        if self.path == "/episodes/broken/act":
            self._send(500, {"error": "bot hbroken is gone: socket closed"})
        else:
            self._send(200, _OBSERVATION)

    def do_DELETE(self) -> None:
        self.requests.append(("DELETE", self.path, None))
        self._send(200, {"closed": self.path != "/episodes/unknown"})

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - BaseHTTPRequestHandler's signature
        pass

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubSidecar)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.backend = MineflayerBackend(url=f"http://127.0.0.1:{cls.server.server_port}", action_timeout=90)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _StubSidecar.requests.clear()

    def test_reset_sends_the_task_start_and_reads_the_observation(self):
        task = get_task("into_the_nether")
        (observation,) = self.backend.reset([EpisodeStart("e1", task, 7)])
        self.assertEqual(observation, Observation.from_dict(_OBSERVATION))
        method, path, body = _StubSidecar.requests[0]
        self.assertEqual((method, path), ("POST", "/episodes"))
        self.assertEqual(body, {"episode_id": "e1", "seed": 7, "task": {"id": "into_the_nether"}})

    def test_reset_sends_a_drills_kit(self):
        self.backend.reset([EpisodeStart("e1", get_task("smelting_drill"), 7)])
        _, _, body = _StubSidecar.requests[0]
        self.assertEqual(body["task"], {"id": "smelting_drill", "kit": {"stone_pickaxe": 1, "furnace": 1, "coal": 4}})

    def test_step_runs_a_batch_with_each_actions_budget(self):
        moves = [
            ("e1", parse_action("mine", {"block": "Oak Log", "count": 3})),
            ("e2", parse_action("wait", {"seconds": 300})),
            ("e3", parse_action("smelt", {"item": "iron_ingot", "count": 12})),
        ]
        observations = self.backend.step(moves)
        self.assertEqual(len(observations), 3)
        sent = {path: body for _, path, body in _StubSidecar.requests}
        self.assertEqual(
            sent["/episodes/e1/act"], {"action": "mine", "args": {"block": "oak_log", "count": 3}, "timeout_s": 90}
        )
        self.assertEqual(sent["/episodes/e2/act"]["timeout_s"], 315)
        self.assertEqual(sent["/episodes/e3/act"]["timeout_s"], 150)

    def test_a_sidecar_fault_raises_with_its_reason(self):
        with self.assertRaisesRegex(MineflayerError, "500: bot hbroken is gone"):
            self.backend.step([("broken", parse_action("eat", {}))])

    def test_close_tolerates_unknown_ids(self):
        self.backend.close(["e1", "unknown"])
        self.assertEqual([path for _, path, _ in _StubSidecar.requests], ["/episodes/e1", "/episodes/unknown"])

    def test_episodes_spread_over_sidecars_and_stay_on_their_own(self):
        class _SecondSidecar(_StubSidecar):
            requests: list[tuple[str, str, dict | None]] = []

        second = ThreadingHTTPServer(("127.0.0.1", 0), _SecondSidecar)
        threading.Thread(target=second.serve_forever, daemon=True).start()
        self.addCleanup(second.shutdown)
        self.addCleanup(second.server_close)
        urls = [f"http://127.0.0.1:{port}" for port in (self.server.server_port, second.server_port)]
        backend = MineflayerBackend(url=",".join(urls))
        backend.reset([EpisodeStart(f"e{i}", get_task("iron_age"), i) for i in range(4)])
        backend.step([(f"e{i}", parse_action("wait", {"seconds": 1})) for i in range(4)])
        backend.close([f"e{i}" for i in range(4)])
        for stub in (_StubSidecar, _SecondSidecar):
            started = {body["episode_id"] for method, path, body in stub.requests if path == "/episodes"}
            self.assertEqual(len(started), 2, stub.__name__)  # the four episodes split evenly
            acted = {path.split("/")[2] for method, path, _ in stub.requests if path.endswith("/act")}
            closed = {path.split("/")[2] for method, path, _ in stub.requests if method == "DELETE"}
            self.assertEqual((acted, closed), (started, started), stub.__name__)  # each stays where it started

    def test_starts_wait_for_a_free_slot(self):
        class _SlowSidecar(_StubSidecar):
            requests: list[tuple[str, str, dict | None]] = []
            running = peak = 0
            lock = threading.Lock()

            def do_POST(self) -> None:
                with self.lock:
                    type(self).running += 1
                    type(self).peak = max(type(self).peak, type(self).running)
                time.sleep(0.2)
                with self.lock:
                    type(self).running -= 1
                super().do_POST()

        slow = ThreadingHTTPServer(("127.0.0.1", 0), _SlowSidecar)
        threading.Thread(target=slow.serve_forever, daemon=True).start()
        self.addCleanup(slow.shutdown)
        self.addCleanup(slow.server_close)
        backend = MineflayerBackend(url=f"http://127.0.0.1:{slow.server_port}", max_concurrent_starts=2)
        backend.reset([EpisodeStart(f"e{i}", get_task("iron_age"), i) for i in range(6)])
        self.assertEqual(_SlowSidecar.peak, 2)
        self.assertEqual(len(_SlowSidecar.requests), 6)

    def test_an_unreachable_sidecar_raises(self):
        backend = MineflayerBackend(url="http://127.0.0.1:9", action_timeout=1)
        with self.assertRaisesRegex(MineflayerError, "unreachable"):
            backend.reset([EpisodeStart("e1", get_task("iron_age"), 0)])


def _sidecar_up() -> bool:
    try:
        with urllib.request.urlopen(SIDECAR_URL + "/health", timeout=2) as response:
            return json.loads(response.read()).get("ok") is True
    except OSError:
        return False


def _rcon(command: str) -> str:
    """Run a server command over RCON (Source RCON: login, then one command) and return its reply."""
    host, port, password = RCON.split(":", 2)
    with socket.create_connection((host, int(port)), timeout=10) as connection:

        def send(kind: int, body: str) -> str:
            packet = struct.pack("<ii", 1, kind) + body.encode() + b"\x00\x00"
            connection.sendall(struct.pack("<i", len(packet)) + packet)
            (size,) = struct.unpack("<i", connection.recv(4))
            data = b""
            while len(data) < size:
                data += connection.recv(size - len(data))
            return data[8:-2].decode()

        send(3, password)
        return send(2, command)


def _act(episode_id: str, action: str, args: dict, timeout_s: float) -> dict:
    """One action straight through the sidecar's HTTP API, with a timeout of the test's choosing."""
    body = json.dumps({"action": action, "args": args, "timeout_s": timeout_s}).encode()
    request = urllib.request.Request(
        f"{SIDECAR_URL}/episodes/{episode_id}/act",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout_s + 60) as response:
        return json.loads(response.read())


@unittest.skipUnless(_sidecar_up(), f"no Mineflayer sidecar at {SIDECAR_URL}; start mineflayer/compose.yaml")
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.backend = MineflayerBackend(url=SIDECAR_URL)
        self.ids: list[str] = []

    def tearDown(self):
        self.backend.close(self.ids)

    def _start(self, task_id: str, seed: int) -> Observation:
        episode_id = f"t{os.getpid()}{len(self.ids)}{task_id[:4]}"
        self.ids.append(episode_id)
        (observation,) = self.backend.reset([EpisodeStart(episode_id, get_task(task_id), seed)])
        return observation

    def test_start_fills_every_field_with_nothing_held(self):
        observation = self._start("pearl_hunt", 3)
        self.assertTrue(observation.result.ok, observation.result.message)
        self.assertEqual(observation.dimension, "overworld")
        self.assertIn(observation.time_of_day, ("day", "night"))
        self.assertEqual((observation.inventory, observation.armor), ({}, {}))
        self.assertEqual(observation.air, 20)
        self.assertEqual(observation.stats["entered:overworld"], 1)
        self.assertEqual(observation.stats["deaths"], 0)
        self.assertTrue(observation.nearby_blocks)

    def test_same_seed_same_start(self):
        first = self._start("iron_age", 11).position
        self.backend.close(self.ids)
        self.ids.clear()
        self.assertEqual(self._start("iron_age", 11).position, first)

    def test_mistakes_fail_with_a_reason(self):
        episode_id = (self._start("iron_age", 5), self.ids[0])[1]
        cases = [
            ("mine", {"block": "unobtainium"}, "not a block"),
            ("craft", {"item": "iron_pickaxe"}, "missing"),
            ("smelt", {"item": "iron_ingot"}, "needs one of"),
            ("equip", {"item": "diamond_sword"}, "no diamond_sword"),
            ("eat", {}, "not hungry"),
        ]
        for tool, args, reason in cases:
            (observation,) = self.backend.step([(episode_id, parse_action(tool, args))])
            self.assertFalse(observation.result.ok, tool)
            self.assertIn(reason, observation.result.message, tool)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to flood the player")
    def test_a_flooded_player_is_interrupted_once_and_can_swim_out(self):
        start = self._start("stone_age", 2)
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        _rcon(f"execute at {player} run fill ~-2 ~-1 ~-2 ~2 ~3 ~2 minecraft:water")
        (sinking,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 30}))])
        self.assertIn("running out of air", sinking.result.message)
        self.assertLess(sinking.air, 10)
        x, y, z = start.position
        (escape,) = self.backend.step([(episode_id, parse_action("goto", {"x": x + 8, "y": y, "z": z}))])
        self.assertNotEqual(escape.position, sinking.position)  # the old rule cut it off within a tick, where it was
        self.assertNotIn("died", escape.result.message)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to flood the player")
    def test_the_player_takes_no_harm_between_actions(self):
        self._start("stone_age", 3)
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        _rcon(f"execute at {player} run fill ~-2 ~-1 ~-2 ~2 ~3 ~2 minecraft:water")
        (sinking,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 30}))])
        self.assertIn("running out of air", sinking.result.message)
        time.sleep(20)  # unpaused, a player at air 9 is out of air in about 7 s and drowned about 10 s later
        (after,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 1}))])
        self.assertNotIn("died", after.result.message)
        self.assertEqual(after.stats["deaths"], 0)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to drown a cow beside the player")
    def test_a_mob_drowning_in_sight_leaves_the_players_air_alone(self):
        start = self._start("stone_age", 4)
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        # The player on a dry platform in the air, and five blocks off a cow that cannot swim, held in a water column
        # behind glass: its air falls below 10 of 20 in about 8 s. mineflayer 4.39 took any entity's air for the
        # player's, so the wait ended as running out of air.
        x, y, z = start.position
        top = min(y + 30, 300)  # in the air, under the build limit of 320 even on a mountain start
        _rcon(f"fill {x - 2} {top - 1} {z - 2} {x + 2} {top - 1} {z + 2} minecraft:stone")
        _rcon(f"fill {x - 2} {top} {z - 2} {x + 2} {top + 3} {z + 2} minecraft:air")
        _rcon(f"fill {x + 4} {top - 1} {z - 1} {x + 6} {top + 3} {z + 1} minecraft:glass")
        _rcon(f"fill {x + 5} {top} {z} {x + 5} {top + 2} {z} minecraft:water")
        _rcon(f"summon minecraft:cow {x + 5.5} {top} {z + 0.5} {{NoAI:1b}}")
        _rcon(f"tp {player} {x + 0.5} {top} {z + 0.5}")
        (observation,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 12}))])
        self.assertTrue(observation.result.ok, observation.result.message)
        self.assertEqual(observation.air, 20)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to lift the player")
    def test_a_player_paused_in_the_air_stays_connected(self):
        start = self._start("stone_age", 5)
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        x, y, z = start.position
        _rcon(f"tp {player} {x} {y + 2} {z}")  # off the ground, and a 2-block fall does no damage
        time.sleep(8)  # Paper kicks a survival player that floats 80 ticks unless the server allows flight
        (after,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 1}))])
        self.assertTrue(after.result.ok, after.result.message)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to build the pools")
    def test_a_bucket_used_on_a_named_liquid_fills_from_its_source(self):
        start = self._start("stone_age", 6)  # a start in a river, standing in tall seagrass
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        # A dry platform high above, a water and a lava source sunk into it on either side of the player: a bucket
        # cannot fill through the seagrass the start stands in, which this test is not about.
        x, y, z = start.position
        top = y + 24
        _rcon(f"fill {x - 3} {top - 2} {z - 2} {x + 3} {top - 1} {z + 2} minecraft:stone")
        _rcon(f"fill {x - 3} {top} {z - 2} {x + 3} {top + 3} {z + 2} minecraft:air")
        _rcon(f"setblock {x + 1} {top - 1} {z} minecraft:water")
        _rcon(f"setblock {x - 1} {top - 1} {z} minecraft:lava")
        _rcon(f"tp {player} {x + 0.5} {top} {z + 0.5}")
        _rcon(f"give {player} minecraft:bucket 3")
        # The world is frozen between actions, so the blocks set above reach the bot during the next action, and lava
        # appearing that close interrupts it: a wait takes that interrupt.
        self.backend.step([(episode_id, parse_action("wait", {"seconds": 2}))])
        for liquid in ("water", "lava"):
            (observation,) = self.backend.step(
                [(episode_id, parse_action("use", {"item": "bucket", "target": liquid}))]
            )
            self.assertTrue(observation.result.ok, observation.result.message)
            self.assertNotIn("nothing happened", observation.result.message)
            self.assertEqual(observation.inventory.get(f"{liquid}_bucket"), 1, observation.result.message)
        (unknown,) = self.backend.step(
            [(episode_id, parse_action("use", {"item": "bucket", "target": "lava_source"}))]
        )
        self.assertIn("lava_source is not a block or an entity", unknown.result.message)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to hand the player a pickaxe")
    def test_an_action_that_timed_out_stops_working(self):
        self._start("stone_age", 7)
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        _rcon(f"give {player} minecraft:stone_pickaxe 1")
        # A mine far bigger than 3 s allows: the act returns at the timeout, and the mine's loop has to end with it
        # rather than dig on through the next action.
        timed_out = _act(episode_id, "mine", {"block": "stone", "count": 64}, timeout_s=3)
        self.assertIn("timed out", timed_out["result"]["message"])
        before = timed_out["stats"].get("obtained:cobblestone", 0)
        (after,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 10}))])
        # A drop already on the ground may still be picked up; a mine still running digs one block a second or so.
        self.assertLessEqual(after.stats.get("obtained:cobblestone", 0) - before, 2, after.result.message)

    @unittest.skipUnless(RCON, "needs MINEFLAYER_RCON to build the ore and hand over the pickaxe")
    def test_a_mine_whose_pickaxe_breaks_on_the_way_fails_at_once(self):
        start = self._start("stone_age", 3)
        episode_id = self.ids[0]
        player = "h" + episode_id.replace("-", "")[:15]  # the sidecar's username for an episode id
        x, y, z = start.position
        top = min(y + 30, 300)  # in the air, under the build limit of 320 even on a mountain start
        # A stone block with an iron ore three blocks under the player, the nearest iron ore there is, and a stone
        # pickaxe with two uses left: it breaks digging down, so the bot reaches the ore holding nothing that can
        # harvest it. Without the fix the sidecar then filled its heap and died (mineflayer-tool's equipForBlock
        # calling itself), which this call raises as a dropped connection.
        _rcon(f"fill {x - 3} {top - 4} {z - 3} {x + 3} {top} {z + 3} minecraft:stone")
        _rcon(f"fill {x - 3} {top + 1} {z - 3} {x + 3} {top + 3} {z + 3} minecraft:air")
        _rcon(f"setblock {x} {top - 3} {z} minecraft:iron_ore")
        _rcon(f"tp {player} {x + 0.5} {top + 1} {z + 0.5}")
        _rcon(f"give {player} minecraft:stone_pickaxe[damage=129] 1")
        self.backend.step([(episode_id, parse_action("wait", {"seconds": 1}))])  # the blocks reach the frozen bot
        result = _act(episode_id, "mine", {"block": "iron_ore", "count": 1}, timeout_s=40)["result"]
        self.assertFalse(result["ok"])
        self.assertIn("needs one of", result["message"])
        (after,) = self.backend.step([(episode_id, parse_action("wait", {"seconds": 1}))])
        self.assertTrue(after.result.ok, after.result.message)

    def test_craft_counts_what_it_makes(self):
        # The first seed that starts within sight of a tree: terrain is the world's, not the test's.
        for seed in range(10):
            start = self._start("into_the_nether", seed)
            if any(name.endswith("_log") for name in start.nearby_blocks):
                break
            self.backend.close(self.ids)
            self.ids.clear()
        else:
            self.skipTest("no seed in 0-9 starts within sight of a tree in this world")
        episode_id = self.ids[0]
        # A mob or damage may interrupt the dig, as it would a player; this test is about counting, so it retries.
        for _ in range(3):
            (observation,) = self.backend.step([(episode_id, parse_action("mine", {"block": "log", "count": 2}))])
            if not observation.result.message.startswith("interrupted:"):
                break
        self.assertTrue(observation.result.ok, observation.result.message)
        log = next(name for name in observation.inventory if name.endswith("_log"))
        planks = log.removesuffix("_log") + "_planks"
        (observation,) = self.backend.step([(episode_id, parse_action("craft", {"item": planks, "count": 8}))])
        self.assertTrue(observation.result.ok, observation.result.message)
        self.assertGreaterEqual(observation.inventory.get(planks, 0), 8)
        self.assertEqual(observation.stats[f"obtained:{planks}"], observation.inventory[planks])


class _Died(Exception):
    """The player died, which the script answers by starting over."""


def iron_age_script(service: GameService, episode_id: str, first: dict) -> dict:
    """Play `iron_age` from what each observation shows, starting over once after a death; return the last
    reply. Raises AssertionError when a step fails in a way the script does not recover from."""
    reply = first

    def act(tool: str, **args) -> dict:
        nonlocal reply
        (reply,) = service.step([{"episode_id": episode_id, "tool": tool, "args": args}])
        logger.warning("  %s %s: %s", tool, args, reply["observation"]["result"]["message"])
        if reply["observation"]["result"]["message"].startswith("died"):
            raise _Died(reply["observation"]["result"]["message"])
        return reply["observation"]["result"]

    def until_ok(tool: str, tries: int = 4, **args) -> None:
        for _ in range(tries):
            result = act(tool, **args)
            if result["ok"]:
                return
            if "craft one first" in result["message"]:
                station = "furnace" if tool == "smelt" else "crafting_table"
                act("craft", item=station)
            else:
                act("explore", distance=48)
        raise AssertionError(f"{tool} {args} kept failing: {result['message']}")

    def logs_held() -> dict[str, int]:
        return {name: count for name, count in reply["observation"]["inventory"].items() if name.endswith("_log")}

    def play() -> dict:
        # Gather 7 logs of any wood, a few at a time: an earlier episode of this seed may have felled the trees.
        for _ in range(8):
            missing = 7 - sum(logs_held().values())
            if missing <= 0:
                break
            if not act("mine", block="log", count=missing)["ok"]:
                act("explore", distance=48)
        else:
            raise AssertionError(f"found only {logs_held()} after 8 tries")
        for log, count in logs_held().items():
            until_ok("craft", item=log.removesuffix("_log") + "_planks", count=4 * count)
        until_ok("craft", item="stick", count=8)
        until_ok("craft", item="crafting_table")
        until_ok("craft", item="wooden_pickaxe")
        until_ok("mine", block="stone", count=11)
        until_ok("craft", item="stone_pickaxe")
        until_ok("craft", item="furnace")
        until_ok("mine", block="iron_ore", count=3, tries=8)
        until_ok("smelt", item="iron_ingot", count=3)
        until_ok("craft", item="iron_pickaxe")
        return reply

    for attempt in range(2):
        try:
            return play()
        except _Died:
            if attempt == 1:
                raise
            logger.warning("  died; starting over from nothing")
    raise AssertionError("unreachable")


@unittest.skipUnless(
    os.environ.get("MINEFLAYER_SCRIPTED") == "1" and _sidecar_up(),
    "set MINEFLAYER_SCRIPTED=1 with the Mineflayer stack running",
)
class ScriptedIronAgeTests(unittest.TestCase):
    def test_scripted_iron_age_reaches_every_milestone(self):
        service = GameService(MineflayerBackend(url=SIDECAR_URL))
        (first,) = service.reset([{"task": "iron_age", "seed": int(os.environ.get("MINEFLAYER_SEED", "1"))}])
        try:
            last = iron_age_script(service, first["episode_id"], first)
        finally:
            (score,) = service.close([first["episode_id"]])
        logger.warning(json.dumps(score))
        self.assertTrue(last["done"])
        self.assertTrue(score["root_reached"])
        self.assertEqual(score["objective"], 1.0)
        self.assertEqual(
            sorted(score["milestones_reached"]),
            sorted(["wooden_pickaxe", "stone_pickaxe", "iron_ingots", "iron_pickaxe"]),
        )


if __name__ == "__main__":
    unittest.main()
