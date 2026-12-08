"""Tests for the Halo side: the dataset builder on any host, and the `minecraft` environment inside the Halo image.

Inside the image, from the repository root:
    PYTHONPATH=$PWD:$PWD/competition/minecraft python -m unittest discover -s competition/minecraft/tests
"""

import asyncio
import importlib.util
import json
import threading
import unittest

from halo_env.build_dataset import TEST_SEED_OFFSET, build_rows
from mcgame.backend import build_backend
from mcgame.backends import register_builtin_backends
from mcgame.server import build_server
from mcgame.service import GameService
from test_contract import WINNING_SCRIPT

HALO_AVAILABLE = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("halo") is not None


class DatasetTests(unittest.TestCase):
    def test_rows_carry_task_and_seed(self):
        rows = build_rows(["iron_age", "blaze_hunt"], range(3))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0], {"prompt": "Craft an iron pickaxe.", "task": "iron_age", "seed": 0})

    def test_test_seeds_never_meet_train_seeds(self):
        train = {row["seed"] for row in build_rows(["iron_age"], range(200))}
        test = {row["seed"] for row in build_rows(["iron_age"], range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + 20))}
        self.assertFalse(train & test)


def _call(tool: str, args: dict, call_id: str = "call") -> dict:
    return {
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]
    }


@unittest.skipUnless(HALO_AVAILABLE, "needs the Halo image (torch and halo importable)")
class MinecraftEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_builtin_backends()
        cls.server = build_server(GameService(build_backend("fake")), "127.0.0.1", 0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _environment(self):
        from halo_env.minecraft_environment import MinecraftEnvironment  # noqa: PLC0415 - needs the Halo image

        return MinecraftEnvironment(service_url=self.url, tool_success_reward=0.0, tool_error_penalty=0.05)

    def test_full_game_grades_objective_minus_false_claims(self):
        environment = self._environment()
        environment.verify_backend()

        async def play():
            (episode,), (first,) = await environment.reset_async(
                ["Kill the Ender Dragon."], [{"task": "beat_the_game", "seed": 5}]
            )
            self.assertIn("Task: Kill the Ender Dragon.", first.observation[-1]["content"])
            (claim,) = await environment.step_async([episode], [""], [_call("done", {"goal": "g"})])
            self.assertFalse(claim.done)
            step = None
            for index, (tool, args) in enumerate(WINNING_SCRIPT):
                (step,) = await environment.step_async([episode], [""], [_call(tool, args, f"c{index}")])
                self.assertFalse(step.done and index < len(WINNING_SCRIPT) - 1, (tool, step.observation[-1]))
            return episode, step

        episode, step = asyncio.run(play())
        self.assertTrue(step.done)
        self.assertFalse(step.truncated)
        self.assertAlmostEqual(step.trajectory.total_reward, 1.0 - 0.1)
        metrics = environment.rollout_metrics(step.trajectory)
        self.assertEqual(metrics["outcome/root_reached"], 1.0)
        self.assertEqual(metrics["outcome/solve_rate"], 1.0)
        self.assertEqual(metrics["episode/false_claims"], 1.0)
        environment.cleanup([episode])

    def test_refused_call_is_a_tool_error_and_the_game_goes_on(self):
        environment = self._environment()

        async def play():
            (episode,), _ = await environment.reset_async(["x"], [{"task": "iron_age", "seed": 1}])
            (bad,) = await environment.step_async(
                [episode], [""], [_call("plan", {"parent": "g.9", "subgoals": [{"text": "a"}]})]
            )
            (good,) = await environment.step_async([episode], [""], [_call("mine", {"block": "oak_log"}, "c2")])
            return episode, bad, good

        episode, bad, good = asyncio.run(play())
        self.assertIn("no goal 'g.9'", bad.observation[-1]["content"])
        self.assertFalse(bad.done)
        self.assertIn("mined 1 oak_log", good.observation[-1]["content"])
        environment.cleanup([episode])


if __name__ == "__main__":
    unittest.main()
