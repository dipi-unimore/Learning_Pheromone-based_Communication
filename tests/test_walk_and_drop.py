import csv
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agents.IQLearning import iql
from environments.slime.slime import Slime
import slime_deterministic_mixed as experiment


class TestWalkAndDrop(unittest.TestCase):
    def setUp(self):
        config = experiment.read_nolearn_params("agents/NoLearning/config/nolearn-params.json")
        self.params = config["env_params"]
        self.params.update(cluster_learners=2, scatter_learners=2, episode_ticks=3, lay_area=0)

    def test_action_walks_and_deposits_in_one_step(self):
        env = Slime(10, **self.params)
        try:
            env.reset()
            agent = env.agent_selection
            agent_id = int(agent)
            original_position = env.learners[agent_id]["pos"]
            self.assertTrue(env.action_space(agent).contains(4))

            with patch.object(env, "do_action0", side_effect=AssertionError("separate walk")), \
                 patch.object(env, "do_action1", side_effect=AssertionError("separate deposit")):
                env.step(4)

            new_position = env.learners[agent_id]["pos"]
            self.assertNotEqual(original_position, new_position)
            self.assertEqual(env.patches[original_position]["chemical"], 0)
            self.assertEqual(env.patches[new_position]["chemical"], self.params["lay_amount"])
        finally:
            env.close()

    def test_walk_and_drop_rejects_misleading_action_positions(self):
        self.params["actions"] = ["walk-and-drop", "random-walk", "drop-chemical"]
        with self.assertRaisesRegex(ValueError, "fifth action"):
            Slime(10, **self.params)

    def assert_walk_and_drop_counts(self, output_file):
        with open(output_file, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for population, prefix in (("Cluster", "cluster"), ("Scatter", "scatter")):
            self.assertEqual(int(row[f"{population} walk-and-drop"]), 6)
            self.assertEqual(int(row[f"{population} random-walk"]), 0)
            self.assertEqual(int(row[f"{population} drop-chemical"]), 0)
            for agent in range(2):
                self.assertEqual(int(row[f"({prefix}_learner {agent})-walk-and-drop"]), 3)
                self.assertEqual(int(row[f"({prefix}_learner {agent})-random-walk"]), 0)
                self.assertEqual(int(row[f"({prefix}_learner {agent})-drop-chemical"]), 0)

    def test_csv_counts_only_selected_walk_and_drop_for_both_populations(self):
        env = Slime(10, **self.params)
        log_params = {
            "test_log_every": 1,
            "buffer_size": 10,
            "eval_output_file": "output",
            "eval_params_file": "params",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            logger, log_every = experiment.create_logger(tmpdir, self.params, 1, log_params)
            with patch.object(experiment.deterministic_policy, "mixed_policy", return_value=4), \
                 patch.object(experiment, "tqdm", side_effect=lambda iterable, **kwargs: iterable):
                experiment.run(env, self.params, 1, log_every, logger)

            self.assert_walk_and_drop_counts(logger.output_file)

    def test_iql_csv_counts_only_selected_walk_and_drop(self):
        env = Slime(10, **self.params)
        n_obs = env.observations_n()
        n_actions = env.actions_n()
        (episodes, cluster_dict, cluster_actions, cluster_action, cluster_reward,
         scatter_actions, scatter_action, scatter_reward) = iql.create_agent(
            self.params, {"test_episodes": 1}, n_obs, n_actions, train=False
        )
        qtable = np.zeros((4, n_obs, n_actions))
        qtable[:, :, 4] = 1
        log_params = {
            "test_log_every": 1,
            "buffer_size": 10,
            "eval_output_file": "output",
            "eval_params_file": "params",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            logger, log_every = experiment.create_logger(tmpdir, self.params, 1, log_params)
            with patch.object(iql, "tqdm", side_effect=lambda iterable, **kwargs: iterable):
                iql.eval(
                    env, self.params, cluster_dict, cluster_actions, cluster_action,
                    cluster_reward, scatter_actions, scatter_action, scatter_reward,
                    episodes, qtable, log_every, logger,
                )
            self.assert_walk_and_drop_counts(logger.output_file)


if __name__ == "__main__":
    unittest.main()
