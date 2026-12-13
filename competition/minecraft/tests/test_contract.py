"""Contract tests: actions, checks, the goal tree, scoring, and a full game over HTTP against the fake backend.

cd competition/minecraft && python3 -m unittest discover -s tests
"""

import threading
import unittest

from agent.evaluate import EVAL_TASKS
from mcgame.actions import WORLD_ACTIONS, ActionError, parse_action
from mcgame.backend import build_backend
from mcgame.backends import fake as fake_backend
from mcgame.backends import register_builtin_backends
from mcgame.checks import is_satisfied, validate_check
from mcgame.client import GameClient, GameServiceError
from mcgame.goals import GoalError, GoalTree
from mcgame.observation import ActionResult, Observation, render_observation
from mcgame.server import build_server
from mcgame.service import GameService
from mcgame.tasks import TASKS

# A scripted game that beats the fake backend from nothing.
WINNING_SCRIPT = [
    ("mine", {"block": "oak_log", "count": 3}),
    ("craft", {"item": "oak_planks", "count": 12}),
    ("craft", {"item": "stick", "count": 12}),
    ("craft", {"item": "wooden_pickaxe"}),
    ("mine", {"block": "stone", "count": 11}),
    ("craft", {"item": "stone_pickaxe"}),
    ("craft", {"item": "furnace"}),
    ("mine", {"block": "coal_ore", "count": 5}),
    ("mine", {"block": "iron_ore", "count": 6}),
    ("smelt", {"item": "iron_ingot", "count": 6}),
    ("craft", {"item": "iron_pickaxe"}),
    ("mine", {"block": "diamond_ore", "count": 3}),
    ("craft", {"item": "diamond_pickaxe"}),
    ("craft", {"item": "iron_sword"}),
    ("mine", {"block": "obsidian", "count": 10}),
    ("mine", {"block": "gravel"}),
    ("craft", {"item": "flint_and_steel"}),
    ("use", {"item": "flint_and_steel"}),
    ("attack", {"target": "blaze", "count": 3}),
    ("wait", {"seconds": 300}),
    ("attack", {"target": "blaze", "count": 3}),
    ("craft", {"item": "blaze_powder", "count": 12}),
    ("use", {"item": "flint_and_steel"}),
    ("wait", {"seconds": 300}),
    ("attack", {"target": "enderman", "count": 4}),
    ("wait", {"seconds": 300}),
    ("attack", {"target": "enderman", "count": 4}),
    ("wait", {"seconds": 300}),
    ("attack", {"target": "enderman", "count": 4}),
    ("craft", {"item": "ender_eye", "count": 12}),
    ("use", {"item": "ender_eye"}),
    ("wait", {"seconds": 300}),
    ("attack", {"target": "ender_dragon"}),
]


def _observation(**changes) -> Observation:
    base = {
        "result": ActionResult(True, "ok"),
        "position": (0, 64, 0),
        "dimension": "overworld",
        "time_of_day": "day",
        "health": 20.0,
        "food": 20,
        "air": 20,
        "game_time": 0.0,
        "held": None,
    }
    return Observation(**{**base, **changes})


class ActionTests(unittest.TestCase):
    def test_fills_defaults_and_normalizes_names(self):
        action = parse_action("mine", {"block": "minecraft:Oak Log"})
        self.assertEqual(action.args, {"block": "oak_log", "count": 1})
        self.assertTrue(action.is_world_action)

    def test_refuses_unknown_tool_extra_arg_and_bad_type(self):
        for name, args in [
            ("fly", {}),
            ("mine", {"block": "stone", "speed": 2}),
            ("mine", {"block": 3}),
            ("mine", {"block": "stone", "count": 0}),
            ("mine", {}),
        ]:
            with self.subTest(name=name, args=args), self.assertRaises(ActionError):
                parse_action(name, args)

    def test_goto_needs_exactly_one_form(self):
        parse_action("goto", {"x": 1, "y": 2, "z": 3})
        parse_action("goto", {"target": "village"})
        for args in [{}, {"x": 1, "y": 2}, {"x": 1, "y": 2, "z": 3, "target": "oak_log"}]:
            with self.subTest(args=args), self.assertRaises(ActionError):
                parse_action("goto", args)


class CheckTests(unittest.TestCase):
    def test_checks_read_inventory_dimension_and_stats(self):
        observation = _observation(dimension="nether", inventory={"iron_ingot": 3}, stats={"killed:blaze": 2})
        self.assertTrue(is_satisfied(validate_check({"has": {"iron_ingot": 3}}), observation))
        self.assertFalse(is_satisfied(validate_check({"has": {"iron_ingot": 4}}), observation))
        self.assertTrue(is_satisfied(validate_check({"dimension": "nether"}), observation))
        both = {"all": [{"dimension": "nether"}, {"stat": {"killed:blaze": 3}}]}
        self.assertFalse(is_satisfied(validate_check(both), observation))
        either = {"any": [{"dimension": "end"}, {"stat": {"killed:blaze": 2}}]}
        self.assertTrue(is_satisfied(validate_check(either), observation))

    def test_refuses_malformed_checks(self):
        for check in [
            {},
            {"has": {}},
            {"has": {"x": 0}},
            {"dimension": "moon"},
            {"all": []},
            {"near": "x"},
            {"has": {"x": 1}, "dimension": "end"},
        ]:
            with self.subTest(check=check), self.assertRaises(ValueError):
                validate_check(check)


class GoalTreeTests(unittest.TestCase):
    def test_false_claim_counts_and_goal_stays_open(self):
        tree = GoalTree("win", None)
        (goal_id,) = tree.plan("g", [{"text": "get iron", "check": {"has": {"iron_ingot": 3}}}])
        self.assertEqual(goal_id, "g.1")
        message = tree.claim_done("g.1", _observation())
        self.assertIn("not done", message)
        self.assertEqual(tree.false_claims, 1)
        self.assertEqual(tree.update(_observation(inventory={"iron_ingot": 3})), ["g.1"])
        with self.assertRaises(GoalError):
            tree.claim_done("g.1", _observation())

    def test_ids_nest_and_root_cannot_be_dropped(self):
        tree = GoalTree("win", None)
        tree.plan("g", [{"text": "a"}, {"text": "b"}])
        self.assertEqual(tree.plan("g.2", [{"text": "b1"}]), ["g.2.1"])
        with self.assertRaises(GoalError):
            tree.drop("g", "bored")
        tree.drop("g.2", "other way")
        self.assertIn("[-] g.2: b", tree.render())
        self.assertNotIn("g.2.1", tree.render())

    def test_replanning_is_the_models_choice_and_copied_ids_resolve(self):
        tree = GoalTree("win", None)
        spec = {"text": "Get iron", "check": {"has": {"iron_ingot": 3}}}
        self.assertEqual(tree.plan("g", [spec]), ["g.1"])
        self.assertEqual(tree.plan("g", [spec]), ["g.2"])  # a twin of an open goal is allowed; turns are its cost
        self.assertEqual(tree.drop("g.2: Get iron (check: has iron_ingot>=3)", "copied line"), "g.2 dropped")


class TaskTests(unittest.TestCase):
    def test_tasks_validate(self):
        self.assertIn("beat_the_game", TASKS)
        for task in TASKS.values():
            with self.subTest(task=task.id):
                self.assertTrue(task.milestones)
                self.assertGreater(task.max_turns, 0)

    def test_only_drills_start_with_a_kit_and_their_milestones_skip_it(self):
        for task_id in EVAL_TASKS:
            self.assertEqual(TASKS[task_id].kit, {}, task_id)
        drills = [task for task in TASKS.values() if task.kit]
        self.assertEqual(
            sorted(task.id for task in drills),
            ["iron_drill", "obsidian_cast_drill", "portal_frame_drill", "smelting_drill"],
        )
        self.assertEqual(TASKS["portal_frame_drill"].kit, {"obsidian": 12, "cobblestone": 16, "flint_and_steel": 1})
        self.assertNotIn("obsidian", TASKS["obsidian_cast_drill"].kit)
        self.assertEqual(TASKS["into_the_nether"].kit, {})
        for drill in drills:
            counted = {stat for milestone in drill.milestones for stat in milestone.check["stat"]}
            self.assertFalse(counted & {f"obtained:{item}" for item in drill.kit}, drill.id)


class GameOverHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_builtin_backends()
        cls.server = build_server(GameService(build_backend("fake")), "127.0.0.1", 0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.client = GameClient(f"http://127.0.0.1:{cls.server.server_address[1]}")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_scripted_game_beats_the_dragon(self):
        (first,) = self.client.reset([{"task": "beat_the_game", "seed": 7}])
        episode = first["episode_id"]
        self.assertIn("goals:", first["text"])
        self.client.step(
            [
                {
                    "episode_id": episode,
                    "tool": "plan",
                    "args": {
                        "parent": "g",
                        "subgoals": [{"text": "iron pickaxe", "check": {"has": {"iron_pickaxe": 1}}}],
                    },
                }
            ]
        )
        (claim,) = self.client.step([{"episode_id": episode, "tool": "done", "args": {"goal": "g.1"}}])
        self.assertFalse(claim["done"])
        reply = None
        for tool, args in WINNING_SCRIPT:
            (reply,) = self.client.step([{"episode_id": episode, "tool": tool, "args": args}])
            self.assertTrue(reply["observation"]["result"]["ok"], (tool, args, reply["text"]))
        self.assertTrue(reply["done"])
        self.assertEqual(reply["objective"], 1.0)
        (score,) = self.client.close([episode])
        self.assertTrue(score["root_reached"])
        self.assertEqual(score["false_claims"], 1)
        self.assertEqual(len(score["milestones_reached"]), len(TASKS["beat_the_game"].milestones))

    def test_batched_episodes_and_partial_credit(self):
        replies = self.client.reset([{"task": "iron_age", "seed": 1}, {"task": "wood_age", "seed": 2}])
        iron, wood = (reply["episode_id"] for reply in replies)
        steps = self.client.step(
            [
                {"episode_id": iron, "tool": "mine", "args": {"block": "oak_log", "count": 3}},
                {"episode_id": wood, "tool": "mine", "args": {"block": "gravel", "count": 2}},
            ]
        )
        self.assertEqual(steps[1]["observation"]["inventory"], {"flint": 2})
        for tool, args in WINNING_SCRIPT[1:4]:
            self.client.step([{"episode_id": iron, "tool": tool, "args": args}])
        (score,) = self.client.score([iron])
        self.assertEqual(score["milestones_reached"], ["logs", "planks", "sticks", "wooden_pickaxe"])
        # 3 x 0.25 + 1.0 of iron_age's 5 x 0.25 + 4 x 1.0
        self.assertAlmostEqual(score["objective"], 1.75 / 5.25)
        self.client.close([iron, wood])

    def test_bad_calls_reach_the_model_not_the_backend(self):
        (first,) = self.client.reset([{"task": "iron_age", "seed": 3}])
        episode = first["episode_id"]
        (reply,) = self.client.step([{"episode_id": episode, "tool": "mine", "args": {"block": "stone"}}])
        self.assertFalse(reply["observation"]["result"]["ok"])
        self.assertIn("stone needs one of wooden_pickaxe, stone_pickaxe", reply["text"])
        (reply,) = self.client.step([{"episode_id": episode, "tool": "teleport", "args": {}}])
        self.assertIn("unknown tool", reply["text"])
        (score,) = self.client.close([episode])
        self.assertEqual(score["invalid_actions"], 1)
        with self.assertRaises(GameServiceError):
            self.client.step([{"episode_id": episode, "tool": "wait", "args": {"seconds": 1}}])

    def test_placed_furnace_smelts_until_the_player_walks_away(self):
        (first,) = self.client.reset([{"task": "smelting", "seed": 4}])
        episode = first["episode_id"]

        def act(tool, args):
            (reply,) = self.client.step([{"episode_id": episode, "tool": tool, "args": args}])
            return reply

        for tool, args in WINNING_SCRIPT[:9]:  # from nothing to a furnace, coal and raw iron
            act(tool, args)
        placed = act("place", {"block": "furnace"})
        self.assertEqual(placed["observation"]["nearby_blocks"]["furnace"], 1.0)
        self.assertTrue(act("smelt", {"item": "iron_ingot"})["observation"]["result"]["ok"])
        act("explore", {"direction": "north"})
        self.assertIn("no furnace", act("smelt", {"item": "iron_ingot"})["text"])
        self.client.close([episode])

    def test_a_drill_starts_holding_its_kit_and_counts_only_later_gains(self):
        (first,) = self.client.reset([{"task": "iron_drill", "seed": 6}])
        episode = first["episode_id"]
        self.assertEqual(first["observation"]["inventory"], TASKS["iron_drill"].kit)
        self.assertIn("Craft an iron pickaxe.", first["task_prompt"])
        for tool, args in [*WINNING_SCRIPT[7:10], ("craft", {"item": "iron_pickaxe"})]:  # coal, iron, smelt, craft
            (reply,) = self.client.step([{"episode_id": episode, "tool": tool, "args": args}])
            self.assertTrue(reply["observation"]["result"]["ok"], (tool, args, reply["text"]))
        self.assertTrue(reply["done"])
        (score,) = self.client.close([episode])
        self.assertEqual(score["milestones_reached"], ["raw_iron", "iron_ingots", "iron_pickaxe"])
        self.assertEqual(score["objective"], 1.0)

    def test_a_kit_is_held_not_obtained(self):
        (first,) = self.client.reset([{"task": "smelting_drill", "seed": 6}])
        self.assertEqual(first["observation"]["inventory"]["coal"], 4)
        self.assertNotIn("obtained:coal", first["observation"]["stats"])
        (reply,) = self.client.step(
            [{"episode_id": first["episode_id"], "tool": "mine", "args": WINNING_SCRIPT[7][1]}]
        )
        self.assertEqual(reply["observation"]["stats"]["obtained:coal"], 5)  # the 5 mined, not the kit's 4
        self.client.close([first["episode_id"]])

    def test_game_time_budget_ends_the_episode(self):
        (first,) = self.client.reset([{"task": "wood_age", "seed": 5}])
        episode = first["episode_id"]
        self.assertIn("time used 0:00 of 5:00", first["text"])
        (reply,) = self.client.step([{"episode_id": episode, "tool": "wait", "args": {"seconds": 200}}])
        self.assertIn("time used 3:20 of 5:00", reply["text"])
        self.assertFalse(reply["done"])
        (reply,) = self.client.step([{"episode_id": episode, "tool": "wait", "args": {"seconds": 100}}])
        self.assertTrue(reply["done"])
        self.assertEqual(reply["turns"], 2)
        self.client.close([episode])

    def test_a_reset_can_replace_the_budget_and_turn_cap(self):
        (first,) = self.client.reset([{"task": "wood_age", "seed": 5, "time_budget_s": 600, "max_turns": 3}])
        episode = first["episode_id"]
        self.assertIn("You have 10:00 of game time", first["task_prompt"])
        (reply,) = self.client.step([{"episode_id": episode, "tool": "wait", "args": {"seconds": 300}}])
        self.assertIn("time used 5:00 of 10:00", reply["text"])
        self.assertFalse(reply["done"])
        self.client.step([{"episode_id": episode, "tool": "wait", "args": {"seconds": 1}}])
        (reply,) = self.client.step([{"episode_id": episode, "tool": "wait", "args": {"seconds": 1}}])
        self.assertTrue(reply["done"])
        self.assertEqual(reply["turns"], 3)
        self.client.close([episode])

    def test_every_world_action_costs_game_time_in_the_fake(self):
        self.assertEqual(set(fake_backend.ACTION_SECONDS), WORLD_ACTIONS)

    def test_rendering_stays_short(self):
        (first,) = self.client.reset([{"task": "beat_the_game", "seed": 0}])
        self.assertLess(len(first["text"].split()), 300)
        self.client.close([first["episode_id"]])

    def test_scan_returns_looking_at_and_block_coordinates(self):
        (first,) = self.client.reset([{"task": "into_the_nether", "seed": 4}])
        episode = first["episode_id"]
        (reply,) = self.client.step([{"episode_id": episode, "tool": "scan", "args": {"radius": 4, "block": "obsidian"}}])
        self.assertTrue(reply["observation"]["result"]["ok"])
        self.assertIn("looking at: obsidian at", reply["observation"]["result"]["message"])
        self.assertIn("blocks(r=4): obsidian(", reply["observation"]["result"]["message"])
        self.client.close([episode])


class RenderTests(unittest.TestCase):
    def test_craftable_line_only_when_listed(self):
        self.assertNotIn("can craft now", render_observation(_observation()))
        text = render_observation(_observation(craftable=["stick", "crafting_table"]))
        self.assertIn("can craft now: crafting_table, stick", text)

    def test_render_has_every_section(self):
        text = render_observation(_observation(inventory={"oak_log": 2}))
        for section in (
            "last action:",
            "at 0 64 0",
            "health",
            "inventory: oak_log 2",
            "nearby blocks:",
            "nearby entities:",
        ):
            self.assertIn(section, text)

    def test_render_includes_nearby_block_positions(self):
        text = render_observation(
            _observation(
                nearby_blocks={"lava": 2.0, "stone": 1.0},
                nearby_block_positions={"lava": (10, 62, -5)},
            )
        )
        self.assertIn("stone 1m", text)
        self.assertIn("lava (10 62 -5, 2m)", text)


if __name__ == "__main__":
    unittest.main()
