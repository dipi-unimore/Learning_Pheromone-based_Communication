import unittest
from unittest.mock import patch

import numpy as np

from agents.NoLearning import deterministic_policy


class TestNoLearningPolicies(unittest.TestCase):
    def test_clustering_phases_and_interruptions(self):
        no_pheromone_state = {}
        alternation_state = {}
        empty = np.zeros(5)
        sensed = np.array([0, 0, 1, 0, 0])

        def action(agent, state):
            return deterministic_policy.mixed_policy(
                "c", agent, state, 0.9, 5, no_pheromone_state, alternation_state
            )

        with patch.object(deterministic_policy.random, "randint", return_value=5):
            self.assertEqual([action(0, empty) for _ in range(5)], [1] * 5)
            self.assertEqual(action(0, empty), 0)
            self.assertEqual(action(1, empty), 1)
            self.assertEqual([action(0, sensed) for _ in range(3)], [1, 2, 1])
            self.assertNotIn(0, no_pheromone_state)
            self.assertIn(1, no_pheromone_state)
            self.assertEqual(action(0, empty), 1)
            self.assertNotIn(0, alternation_state)
            self.assertEqual(no_pheromone_state[0]["remaining_ticks"], 4)

    def test_scattering_threshold_and_observation_range(self):
        policy = deterministic_policy.deterministic_scattering_policy
        self.assertEqual(policy(np.array([0.9, 0.1, 2.0]), 0.9, 2), 1)
        self.assertEqual(policy(np.array([0.9, 1.0, 0.0]), 0.9, 2), 3)

    def test_walk_and_drop_clustering_threshold_and_observation_range(self):
        policy = deterministic_policy.walk_and_drop_clustering_policy
        self.assertEqual(policy(np.array([0.0, 0.0, 0.0]), 0.9, 3), 4)
        self.assertEqual(policy(np.array([0.9, 0.1, 2.0]), 0.9, 2), 4)
        self.assertEqual(policy(np.array([0.9, 1.0, 0.0]), 0.9, 2), 2)

    def test_walk_and_drop_selection_preserves_scattering_policy(self):
        def action(mode, state):
            return deterministic_policy.mixed_policy(
                mode, 0, np.array(state), 0.9, 2, {}, {},
                clustering_policy="walk-and-drop-follow",
            )

        self.assertEqual(action("c", [0.0, 0.0]), 4)
        self.assertEqual(action("c", [0.0, 1.0]), 2)
        self.assertEqual(action("s", [0.0, 0.0]), 1)
        self.assertEqual(action("s", [0.0, 1.0]), 3)

    def test_legacy_policy_is_unchanged(self):
        policy = deterministic_policy.policy
        self.assertEqual(policy(np.array([1.0, 1.0]), 0.9), 5)
        self.assertEqual(policy(np.array([1.0, 0.9]), 0.9), 4)


if __name__ == "__main__":
    unittest.main()
