import csv
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from environments.slime.slime import Slime
import slime_deterministic_mixed as experiment


class TestDeterministicMixedSeeds(unittest.TestCase):
    def test_seed_selection_and_precedence(self):
        cases = [
            ([], list(range(10, 101, 10))),
            (["--random_seed", "99"], [99]),
            (["--random_seeds", "11", "22"], [11, 22]),
            (["--random_seed", "99", "--random_seeds", "11", "22"], [11, 22]),
        ]
        for cli_args, expected in cases:
            with self.subTest(cli_args=cli_args), patch.object(experiment, "main") as main:
                args = experiment.parse_args(cli_args)
                experiment.run_experiments(args)
                self.assertEqual(
                    [call.args[0].random_seed for call in main.call_args_list],
                    expected,
                )
                self.assertTrue(all(call.args[0].episodes == 100 for call in main.call_args_list))
                self.assertTrue(all(call.args[0].clustering_policy == "phased" for call in main.call_args_list))

    def test_default_seeds_produce_separate_iql_compatible_logs(self):
        config = experiment.read_nolearn_params("agents/NoLearning/config/nolearn-params.json")
        params = config["env_params"]
        params["episode_ticks"] = 3

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "nolearn-params.json")
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump(config, file)
            args = experiment.parse_args(["--nolearn_params_path", config_path, "--episodes", "1"])
            with patch.object(experiment, "__file__", os.path.join(tmpdir, "runner.py")), \
                 patch.object(experiment, "tqdm", side_effect=lambda iterable, **kwargs: iterable):
                experiment.run_experiments(args)

            eval_dir = os.path.join(tmpdir, "runs", "eval")
            run_dirs = os.listdir(eval_dir)
            self.assertEqual(len(run_dirs), 10)
            for seed in range(10, 101, 10):
                matches = [name for name in run_dirs if name.endswith(f"_seed_{seed}")]
                self.assertEqual(len(matches), 1)
                run_dir = os.path.join(eval_dir, matches[0])
                csv_files = [name for name in os.listdir(run_dir) if name.endswith(".csv")]
                self.assertEqual(len(csv_files), 1)
                with open(os.path.join(run_dir, csv_files[0]), newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 1)
                row = rows[0]
                self.assertEqual(int(row["Tick"]), 3)
                self.assertIn("Avg only cluster X episode", row)
                self.assertIn("Avg mixed scatter X episode", row)
                for population in ("Cluster", "Scatter"):
                    self.assertEqual(
                        sum(int(row[f"{population} {action}"]) for action in params["actions"]),
                        30,
                    )

    def test_config_defaults_and_cli_overrides(self):
        config = experiment.read_nolearn_params("agents/NoLearning/config/nolearn-params.json")
        config.update(random_seeds=[8, 9], episodes=2, render=True, clustering_policy="walk-and-drop-follow")
        config["env_params"]["episode_ticks"] = 4
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump(config, file)
            with patch.object(experiment, "main") as main:
                args = experiment.parse_args(["--nolearn_params_path", config_path])
                experiment.run_experiments(args)
                self.assertEqual([call.args[0].random_seed for call in main.call_args_list], [8, 9])
                self.assertTrue(all(call.args[0].render for call in main.call_args_list))
                self.assertTrue(all(call.args[0].episodes == 2 for call in main.call_args_list))
                self.assertTrue(all(call.args[0].clustering_policy == "walk-and-drop-follow" for call in main.call_args_list))
                self.assertTrue(all(call.args[1]["episode_ticks"] == 4 for call in main.call_args_list))

            with patch.object(experiment, "main") as main:
                args = experiment.parse_args([
                    "--nolearn_params_path", config_path, "--random_seed", "42",
                    "--episodes", "3", "--render", "False",
                    "--clustering_policy", "phased",
                ])
                experiment.run_experiments(args)
                run_args = main.call_args.args[0]
                self.assertEqual((run_args.random_seed, run_args.episodes, run_args.render), (42, 3, False))
                self.assertEqual(run_args.clustering_policy, "phased")

    def test_new_policy_requires_walk_and_drop_action(self):
        config = experiment.read_nolearn_params("agents/NoLearning/config/nolearn-params.json")
        config["env_params"]["actions"].remove("walk-and-drop")
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump(config, file)
            args = experiment.parse_args([
                "--nolearn_params_path", config_path, "--clustering_policy", "walk-and-drop-follow",
            ])
            with self.assertRaisesRegex(ValueError, "requires walk-and-drop"):
                experiment.run_experiments(args)

    def test_new_policy_runs_and_logs_selected_actions(self):
        config = experiment.read_nolearn_params("agents/NoLearning/config/nolearn-params.json")
        params = config["env_params"]
        params.update(cluster_learners=2, scatter_learners=2, episode_ticks=2)
        env = Slime(10, **params)
        log_params = {
            "test_log_every": 1,
            "buffer_size": 10,
            "eval_output_file": "output",
            "eval_params_file": "params",
        }

        def observation(_agent):
            sensed = int(env.agent_selection) % 2 == 1
            return np.array([1.0 if sensed else 0.0] * params["sniff_patches"]), 0, False, False, {}

        with tempfile.TemporaryDirectory() as tmpdir:
            logger, log_every = experiment.create_logger(
                tmpdir, params, 1, log_params, clustering_policy="walk-and-drop-follow",
            )
            with patch.object(env, "last", side_effect=observation), \
                 patch.object(experiment, "tqdm", side_effect=lambda iterable, **kwargs: iterable):
                experiment.run(
                    env, params, 1, log_every, logger, clustering_policy="walk-and-drop-follow",
                )
            with open(logger.output_file, newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(int(row["Cluster walk-and-drop"]), 2)
            self.assertEqual(int(row["Cluster move-toward-chemical"]), 2)
            self.assertEqual(int(row["Cluster random-walk"]), 0)
            self.assertEqual(int(row["Cluster drop-chemical"]), 0)
            self.assertEqual(int(row["Scatter drop-chemical"]), 2)
            self.assertEqual(int(row["Scatter move-away-chemical"]), 2)
            with open(logger.params_file, encoding="utf-8") as file:
                self.assertIn('"clustering_policy": "walk-and-drop-follow"', file.read())

    def test_invalid_config_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump({"env_params": {}, "random_seeds": [], "episodes": 1, "render": False}, file)
            with self.assertRaisesRegex(ValueError, "random_seeds"):
                experiment.read_nolearn_params(config_path)


if __name__ == "__main__":
    unittest.main()
