from __future__ import annotations

import tempfile
import unittest

from MCMC.agent import AgentConfig
from MCMC.metrics import CompressionMetrics, Constraints
from MCMC.probe import SyntheticProbe
from MCMC.search import MCMCSearch, SearchConfig
from MCMC.search_space import LayerSpec, LayerwiseSearchSpace


class MCMCTest(unittest.TestCase):
    def test_metrics_and_constraints(self):
        baseline = CompressionMetrics(.5, 100, 20, 1000)
        result = CompressionMetrics(.45, 60, 10, 700)
        self.assertEqual(result.reward_vector(baseline).shape, (4,))
        self.assertTrue(Constraints(max_latency_ms=70, min_map_50_95=.4).feasible(result))

    def test_end_to_end_smoke(self):
        layers = [
            LayerSpec("a", "conv2d", 16, 32, 1, 3, 4608, 1.0, .5, 8, 8),
            LayerSpec("b", "conv2d", 32, 64, 2, 3, 18432, 2.0, .5, 8, 8),
        ]
        baseline = CompressionMetrics(.5, 100, 20, 1000)
        with tempfile.TemporaryDirectory() as output:
            search = MCMCSearch(
                LayerwiseSearchSpace(layers), SyntheticProbe(baseline), baseline,
                Constraints(max_latency_ms=100), output,
                SearchConfig(episodes=3, updates_per_episode=1, seed=1),
                AgentConfig(hidden_dim=16, batch_size=2, preference_batch_size=2, warmup_episodes=1),
            )
            best = search.run()
            self.assertIn("strategy", best)
            self.assertTrue(best["metrics"]["synthetic"])


if __name__ == "__main__":
    unittest.main()
