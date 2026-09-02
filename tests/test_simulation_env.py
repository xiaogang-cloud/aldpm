from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from env.simulation_env import SimulationConfig, SimulationEnv


STATE_KEYS = {
    "gpu_usage", "memory_usage", "bandwidth", "queue_length", "load_history",
    "model_candidates", "pressure", "performance_matrix",
}

REQUEST_INFO_KEYS = {
    "utility", "cost", "cost_source", "violation", "queue_violation_proxy",
    "peak_memory_ratio", "inference_latency_ms", "e2e_latency_ms", "e2e_p95_ms",
    "sla_ms", "sla_violated", "sla_violation_rate_pct", "request_id",
    "request_completed", "completed_frames", "request_energy_mj",
    "energy_per_frame_mj", "aggregate_energy_per_frame_mj", "energy_scope",
    "measured_mAP", "online_map_50_95",
}


class SimulationEnvTest(unittest.TestCase):
    def make_env(self, profile="domain_randomized", sla=100.0, seed=7):
        return SimulationEnv(SimulationConfig(
            num_nodes=3, num_models=10, history_length=8, max_steps=3,
            seed=seed, profile=profile, sla_latency_ms=sla,
            cold_start_min_ms=20.0, cold_start_max_ms=20.0,
            energy_reference_mj_per_frame=100.0,
            model_catalog_path=str(
                Path(__file__).parents[1] / "configs/scheduler_catalogs/vgg19_ssd.json"
            ),
        ))

    def test_state_shapes_match_real_environment(self):
        for profile in ("homogeneous", "domain_randomized"):
            state = self.make_env(profile).reset()
            self.assertEqual(set(state), STATE_KEYS)
            self.assertEqual(state["gpu_usage"].shape, (3, 1))
            self.assertEqual(state["memory_usage"].shape, (3, 1))
            self.assertEqual(state["bandwidth"].shape, (3, 1))
            self.assertEqual(state["queue_length"].shape, (3, 1))
            self.assertEqual(state["load_history"].shape, (3, 8))
            self.assertEqual(state["model_candidates"].shape, (10, 2))
            self.assertEqual(state["pressure"].shape, (3, 1))
            self.assertEqual(state["performance_matrix"].shape, (3, 4, 4))

    def test_request_metrics_use_e2e_sla_and_energy_cost(self):
        env = self.make_env(sla=1.0)
        env.reset()
        env.dispatch(0, 0)
        _, reward, _, info = env.tick()
        self.assertTrue(np.isfinite(reward))
        self.assertTrue(REQUEST_INFO_KEYS.issubset(info))
        self.assertGreater(info["e2e_latency_ms"], info["inference_latency_ms"])
        self.assertEqual(info["violation"], 1.0)
        self.assertEqual(info["cost_source"], "normalized_energy_per_frame")
        self.assertAlmostEqual(
            info["cost"], info["energy_per_frame_mj"] / 100.0
        )
        self.assertNotEqual(info["cost"], info["peak_memory_ratio"])
        self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
        self.assertLessEqual(info["latency_cost"], 3.0)
        self.assertLessEqual(info["energy_cost"], 3.0)
        self.assertGreaterEqual(info["throughput_utility"], 0.0)
        self.assertLessEqual(info["throughput_utility"], 1.0)

    def test_pressure_tracks_backlog_not_tick_delay(self):
        env = self.make_env()
        state = env.reset()
        initial_pressure = float(state["pressure"][0, 0])
        self.assertGreaterEqual(initial_pressure, 0.1)
        self.assertLessEqual(initial_pressure, 0.9)
        env.dispatch(0, 0)
        next_state, _, _, info = env.tick()
        self.assertLess(float(next_state["pressure"][0, 0]), 1.0)
        self.assertAlmostEqual(info["pressure"], float(next_state["pressure"][0, 0]))
        self.assertAlmostEqual(
            next_state["performance_matrix"][0, -1, 2],
            info["energy_per_frame_mj"] / env.config.energy_reference_mj_per_frame,
            places=5,
        )

    def test_domain_randomization_stratifies_five_pressure_bins(self):
        env = self.make_env()
        observed = []
        for _ in range(15):
            pressure = float(env.reset()["pressure"][0, 0])
            observed.append((env._episode_index % 5, pressure))
        for bin_index, pressure in observed:
            lower = 0.05 + bin_index * 0.18
            upper = lower + 0.18
            self.assertGreaterEqual(pressure, lower)
            self.assertLessEqual(pressure, upper)
        self.assertEqual({bin_index for bin_index, _ in observed}, set(range(5)))

    def test_high_pressure_bonus_favors_faster_model(self):
        slow = self.make_env(profile="homogeneous")
        fast = self.make_env(profile="homogeneous")
        slow.reset()
        fast.reset()
        slow._backlog_frames = slow._processing_rate_fps * slow.config.pressure_window_seconds * 0.5
        fast._backlog_frames = fast._processing_rate_fps * fast.config.pressure_window_seconds * 0.5
        slow.dispatch(0, 0)
        fast.dispatch(0, 9)
        _, _, _, slow_info = slow.tick()
        _, _, _, fast_info = fast.tick()
        self.assertGreater(fast_info["pressure_bonus"], slow_info["pressure_bonus"])
        self.assertGreater(slow_info["pressure"], fast_info["pressure"])

    def test_reward_has_different_low_and_high_pressure_oracles(self):
        best_models = []
        for pressure in (0.1, 0.9):
            rewards = []
            for model_id in range(10):
                env = self.make_env(profile="homogeneous", sla=150.0)
                env.reset()
                env._backlog_frames = (
                    env._processing_rate_fps * env.config.pressure_window_seconds * pressure
                )
                env.dispatch(0, model_id)
                rewards.append(env.tick()[1])
            best_models.append(int(np.argmax(rewards)))
        self.assertLessEqual(best_models[0], 5)
        self.assertGreaterEqual(best_models[1], 7)
        self.assertNotEqual(best_models[0], best_models[1])

    def test_reward_exposes_at_least_five_pressure_oracles(self):
        best_models = set()
        for seed in range(10):
            for pressure in np.linspace(0.05, 0.95, 10):
                rewards = []
                for model_id in range(10):
                    env = self.make_env(
                        profile="domain_randomized", sla=150.0, seed=seed
                    )
                    env.reset()
                    env._backlog_frames = (
                        env._processing_rate_fps * env.config.pressure_window_seconds * pressure
                    )
                    env.current_pressure = float(pressure)
                    env.dispatch(0, model_id)
                    rewards.append(env.tick()[1])
                best_models.add(int(np.argmax(rewards)))
        self.assertGreaterEqual(len(best_models), 5)

    def test_episode_summary_has_latest_system_metrics(self):
        env = self.make_env()
        env.reset()
        for model_id in range(3):
            env.dispatch(model_id % 3, model_id)
            env.tick()
        result = env.evaluation_summary()
        self.assertEqual(result["requests_completed"], 3)
        self.assertIsNotNone(result["e2e_p95_ms"])
        self.assertIsNotNone(result["sla_violation_rate_pct"])
        self.assertIsNotNone(result["energy_per_frame_mj"])
        self.assertIsNone(result["online_coco_metrics"])
        self.assertEqual(result["metric_scope"], "synthetic_simulation")


if __name__ == "__main__":
    unittest.main()
