import csv
import os
import tempfile
import unittest
from unittest.mock import patch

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
                self.assertEqual(args.episodes, 10)

    def test_default_seeds_produce_separate_iql_compatible_logs(self):
        args = experiment.parse_args(["--episodes", "1"])
        args.render = False
        params = experiment.build_experiment_params()
        params["episode_ticks"] = 3

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(experiment, "__file__", os.path.join(tmpdir, "runner.py")), \
                 patch.object(experiment, "build_experiment_params", return_value=params), \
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


if __name__ == "__main__":
    unittest.main()
