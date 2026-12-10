"""Tests for the Halo side: the dataset builder on any host, and the `minecraft` environment inside the Halo image.

Inside the image, from the repository root:
    PYTHONPATH=$PWD:$PWD/competition/minecraft python -m unittest discover -s competition/minecraft/tests
"""

import asyncio
import importlib.util
import json
import threading
import types
import unittest
from pathlib import Path

from halo_env.build_dataset import TEST_SEED_OFFSET, build_rows, parse_weights, weighted_rows
from mcgame.backend import build_backend
from mcgame.backends import register_builtin_backends
from mcgame.history import OMITTED_SUFFIX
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

    def test_weights_split_the_train_rows_by_share(self):
        rows = weighted_rows(parse_weights(["smelting=0.6", "iron_age=0.3", "wood_age=0.1"]), 100)
        counts = {task: sum(row["task"] == task for row in rows) for task in ("smelting", "iron_age", "wood_age")}
        self.assertEqual(counts, {"smelting": 60, "iron_age": 30, "wood_age": 10})
        self.assertEqual(sorted(row["seed"] for row in rows if row["task"] == "wood_age"), list(range(10)))

    def test_weights_refuse_unknown_tasks_and_empty_shares(self):
        for spec in ("diamond_age=0.5", "smelting", "smelting=0"):
            with self.assertRaises(ValueError):
                parse_weights([spec])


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

    def test_short_history_cuts_older_replies_in_what_the_engine_reads(self):
        from halo_env.minecraft_environment import MinecraftEnvironment  # noqa: PLC0415 - needs the Halo image

        def play(environment):
            async def run():
                (episode,), _ = await environment.reset_async(["x"], [{"task": "iron_age", "seed": 1}])
                step = None
                for index, (tool, args) in enumerate(WINNING_SCRIPT[:3]):
                    (step,) = await environment.step_async([episode], [""], [_call(tool, args, f"c{index}")])
                environment.cleanup([episode])
                return [message for message in step.observation if message["role"] == "tool"]

            return asyncio.run(run())

        full = self._environment()
        self.assertFalse(full.rewrites_history_in_view)
        self.assertFalse(any(m["content"].endswith(OMITTED_SUFFIX) for m in play(full)))

        short = MinecraftEnvironment(
            service_url=self.url, tool_success_reward=0.0, tool_error_penalty=0.05, keep_last_observations=1
        )
        self.assertTrue(short.rewrites_history_in_view)
        replies = play(short)
        self.assertEqual(len(replies), 3)
        for older in replies[:-1]:
            self.assertTrue(older["content"].startswith("last action:"), older["content"])
            self.assertTrue(older["content"].endswith(OMITTED_SUFFIX))
            self.assertNotIn("\n", older["content"])
        self.assertIn("inventory:", replies[-1]["content"])

    def test_a_solve_earns_its_speed_bonus_and_a_miss_does_not(self):
        from halo_env.minecraft_environment import (  # noqa: PLC0415 - needs the Halo image
            GAME_SCORE_KEY,
            SURVIVAL_KEY,
            MinecraftEnvironment,
            _survival,
        )

        environment = MinecraftEnvironment(service_url=self.url, solve_speed_bonus=0.2, max_turns=100)
        trajectory = types.SimpleNamespace(info={SURVIVAL_KEY: _survival({"health": 20.0, "stats": {}})})
        solved = {"objective": 1.0, "root_reached": True, "turns": 25, "false_claims": 0, "deaths": 0}
        trajectory.info[GAME_SCORE_KEY] = solved
        self.assertAlmostEqual(environment._grade_episode(trajectory).shaping["solve_speed"], 0.2 * 0.75)
        trajectory.info[GAME_SCORE_KEY] = {**solved, "root_reached": False, "objective": 0.6}
        self.assertEqual(environment._grade_episode(trajectory).shaping["solve_speed"], 0.0)
        default = self._environment()
        trajectory.info[GAME_SCORE_KEY] = solved
        self.assertEqual(default._grade_episode(trajectory).shaping["solve_speed"], 0.0)

    def _fight(self, environment, last_count):
        """A zombie fight unarmed (6 health in the fake), then one of `last_count` zombies; returns both steps."""

        async def play():
            (episode,), _ = await environment.reset_async(["x"], [{"task": "iron_age", "seed": 2}])
            (hurt,) = await environment.step_async([episode], [""], [_call("attack", {"target": "zombie"})])
            (last,) = await environment.step_async(
                [episode], [""], [_call("attack", {"target": "zombie", "count": last_count}, "c2")]
            )
            environment.cleanup([episode])
            return hurt, last

        return asyncio.run(play())

    def test_a_death_and_its_damage_are_charged_and_end_the_episode(self):
        from halo_env.minecraft_environment import MinecraftEnvironment  # noqa: PLC0415 - needs the Halo image

        environment = MinecraftEnvironment(
            service_url=self.url, death_penalty=0.15, damage_penalty=0.05, end_on_death=True
        )
        hurt, dead = self._fight(environment, last_count=3)  # 18 more damage against 14 health left
        self.assertFalse(hurt.done)
        self.assertTrue(dead.done)
        shaping = environment._grade_episode(dead.trajectory).shaping
        self.assertAlmostEqual(shaping["deaths"], -0.15)
        self.assertAlmostEqual(shaping["damage"], -0.05)  # 6 in the first fight and the 14 left at the death
        self.assertEqual(environment.rollout_metrics(dead.trajectory)["episode/hp_lost"], 20.0)

    def test_without_the_settings_a_death_costs_nothing_and_play_goes_on(self):
        hurt, dead = self._fight(self._environment(), last_count=3)
        self.assertFalse(dead.done)
        self.assertIn("killed by zombie", dead.observation[-1]["content"])
        environment = self._environment()
        shaping = environment._grade_episode(dead.trajectory).shaping
        self.assertEqual((shaping["deaths"], shaping["damage"], shaping["low_air"]), (0.0, 0.0, 0.0))

    def test_damage_counts_the_health_left_at_a_death_and_turns_short_of_air(self):
        from halo_env.minecraft_environment import _account_step, _survival  # noqa: PLC0415 - needs the Halo image

        survival = _survival({"health": 20.0, "air": 20, "stats": {}})
        _account_step(survival, {"health": 15.0, "air": 8, "stats": {}})  # 5 lost, short of air
        _account_step(survival, {"health": 17.0, "air": 20, "stats": {}})  # healing earns nothing back
        _account_step(survival, {"health": 20.0, "air": 20, "stats": {"deaths": 2}})  # the 17 left, then a full bar
        self.assertEqual(survival["hp_lost"], 5 + 17 + 20)
        self.assertEqual(survival["low_air_turns"], 1)

    def test_short_history_refuses_a_negative_count(self):
        from halo_env.minecraft_environment import MinecraftEnvironment  # noqa: PLC0415 - needs the Halo image

        with self.assertRaises(ValueError):
            MinecraftEnvironment(service_url=self.url, keep_last_observations=-1)


@unittest.skipUnless(HALO_AVAILABLE, "needs the Halo image (torch and halo importable)")
class StepSummaryMetricsTests(unittest.TestCase):
    """The callback must inject the train-summary keys into every training log dict."""

    def _callback(self, samples_per_step=24, steps_total=300):
        from halo_env.step_summary_metrics import PerStepTrainSummary  # noqa: PLC0415 - needs the Halo image

        return PerStepTrainSummary(samples_per_step=samples_per_step, steps_total=steps_total)

    def test_injects_summary_keys_into_training_dicts(self):
        import time

        callback = self._callback()
        callback.on_train_begin(args=None, state=None, control=None)
        callback.on_step_end(args=None, state=None, control=None)
        time.sleep(0.01)
        callback.on_step_end(args=None, state=None, control=None)
        logs = {"loss": 2.0}
        callback.on_log(args=None, state=None, control=None, logs=logs)
        self.assertIn("train_runtime", logs)
        self.assertGreater(logs["train_steps_per_second"], 0.0)
        self.assertEqual(logs["train_samples_per_second"], logs["train_steps_per_second"] * 24)
        self.assertEqual(logs["train_loss"], 2.0)

    def test_progress_series_report_the_run_position(self):
        import time
        import types

        callback = self._callback(steps_total=300)
        callback.on_train_begin(args=None, state=None, control=None)
        callback.on_step_end(args=None, state=None, control=None)
        time.sleep(0.01)
        callback.on_step_end(args=None, state=None, control=None)
        state = types.SimpleNamespace(global_step=2)
        logs = {"loss": 1.0}
        callback.on_log(args=None, state=state, control=None, logs=logs)
        self.assertEqual(logs["progress/steps_done"], 2)
        self.assertEqual(logs["progress/steps_total"], 300)
        self.assertEqual(logs["progress/steps_remaining"], 298)
        self.assertAlmostEqual(logs["progress/fraction"], 2 / 300)
        self.assertGreater(logs["progress/eta_seconds"], 0.0)

    def test_progress_eta_shrinks_as_steps_pass(self):
        import types

        callback = self._callback(steps_total=10)
        callback.on_train_begin(args=None, state=None, control=None)
        callback.on_step_end(args=None, state=None, control=None)
        logs1 = {"loss": 1.0}
        callback.on_log(args=None, state=types.SimpleNamespace(global_step=1), control=None, logs=logs1)
        callback.on_step_end(args=None, state=None, control=None)
        logs2 = {"loss": 1.0}
        callback.on_log(args=None, state=types.SimpleNamespace(global_step=2), control=None, logs=logs2)
        # ETA at step 2 holds fewer remaining steps than at step 1, at the same mean step time.
        self.assertLess(logs2["progress/eta_seconds"], logs1["progress/eta_seconds"])

    def test_train_loss_is_the_running_mean(self):
        callback = self._callback()
        callback.on_train_begin(args=None, state=None, control=None)
        callback.on_step_end(args=None, state=None, control=None)
        first = {"loss": 3.0}
        callback.on_log(args=None, state=None, control=None, logs=first)
        callback.on_step_end(args=None, state=None, control=None)
        second = {"loss": 1.0}
        callback.on_log(args=None, state=None, control=None, logs=second)
        self.assertEqual(second["train_loss"], 2.0)

    def test_eval_and_save_dicts_pass_through(self):
        callback = self._callback()
        callback.on_train_begin(args=None, state=None, control=None)
        eval_logs = {"eval_loss": 1.0}
        callback.on_log(args=None, state=None, control=None, logs=eval_logs)
        self.assertNotIn("train_loss", eval_logs)
        self.assertNotIn("train_runtime", eval_logs)

    def test_train_py_appends_the_callback_to_the_roster(self):
        """train.py must wrap the environmental script's callback build with ours last."""
        import importlib.util
        import types

        environmental = types.ModuleType("scripts.training.grpo.environmental")

        def original(args, training_config, model, context, **kwargs):
            return ["base"]

        environmental.configure_balancing_and_build_callbacks = original
        spec = importlib.util.spec_from_file_location(
            "halo_env_train_probe", Path(__file__).resolve().parent.parent / "halo_env" / "train.py"
        )
        probe = importlib.util.module_from_spec(spec)
        # The file imports halo pieces; on the host, stub them out to test the wiring alone.
        import sys

        stubs = {}
        for name in ("halo_env.registration", "halo.entrypoints.script", "scripts.training.grpo.environmental"):
            stubs[name] = sys.modules.get(name)
            sys.modules[name] = types.ModuleType(name)
        sys.modules["scripts.training.grpo.environmental"] = environmental
        try:
            spec.loader.exec_module(probe)
            built = environmental.configure_balancing_and_build_callbacks(
                None,
                types.SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=24, max_steps=300),
                None,
                None,
            )
        finally:
            for name, module in stubs.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        self.assertEqual(built[0], "base")
        from halo_env.step_summary_metrics import PerStepTrainSummary  # noqa: PLC0415 - needs the Halo image

        self.assertIsInstance(built[-1], PerStepTrainSummary)
        self.assertEqual(built[-1].samples_per_step, 24)
        self.assertEqual(built[-1].steps_total, 300)


if __name__ == "__main__":
    unittest.main()
