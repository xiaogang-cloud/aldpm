from __future__ import annotations

import json
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest

# The repository's lightweight local test environment does not install Paramiko;
# the metric tests never open SSH connections.
if "paramiko" not in sys.modules:
    sys.modules["paramiko"] = types.SimpleNamespace(SSHClient=type("SSHClient", (), {}))

from deploy.real_env import RealDeployEnv
from utils.system_metrics import (
    RequestTelemetry,
    SystemMetricsAccumulator,
    integrate_power_samples_mj,
    parse_tegrastats_power_mw,
)


class _FakePool:
    nodes = {}

    def get(self, node_id):
        return None


class _FakeRunner:
    def start_power_sampling(self, node_id, token, interval_ms):
        return True

    def stop_power_sampling(self, node_id, token, idle_power_mw):
        return {"available": True, "energy_mj": 20.0, "samples": 4}

    def warmup_async(self, node_id, model_name):
        return None

    def run(self, node_id, model_id, model_name, frame_start, frame_end):
        return {
            "latency_ms": 3.0,
            "frames_processed": 2,
            "mAP": 0.5,
            "detections": 4,
            "coco_ground_truth": None,
            "coco_detections": None,
        }


class SystemMetricsTest(unittest.TestCase):
    def test_request_aggregation(self):
        metrics = SystemMetricsAccumulator(sla_ms=100.0)
        metrics.record(RequestTelemetry("a", 50.0, 20.0, 2, 100.0, 10.0))
        metrics.record(RequestTelemetry("b", 150.0, 30.0, 3, 100.0, 20.0))
        result = metrics.summary()
        self.assertAlmostEqual(result["e2e_p95_ms"], 145.0)
        self.assertEqual(result["sla_violation_rate_pct"], 50.0)
        self.assertEqual(result["energy_per_frame_mj"], 6.0)
        self.assertIsNone(result["online_map_50_95"])

    def test_power_parsing_and_integration(self):
        self.assertEqual(parse_tegrastats_power_mw("VDD_IN 5000mW/4500mW"), 5000.0)
        self.assertEqual(
            integrate_power_samples_mj([(0.0, 5000.0), (2.0, 7000.0)], 1000.0),
            10000.0,
        )

    def test_online_map_uses_global_coco_artifacts(self):
        metrics = SystemMetricsAccumulator(sla_ms=100.0)
        for index in range(2):
            metrics.record(RequestTelemetry(str(index), 10.0, 5.0, 1, 100.0, 1.0))
            metrics.coco.add(
                {
                    "info": {}, "licenses": [],
                    "images": [{"id": 1, "width": 100, "height": 100}],
                    "annotations": [{
                        "id": 1, "image_id": 1, "category_id": 1,
                        "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0,
                    }],
                    "categories": [{"id": 1, "name": "vehicle"}],
                },
                [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": .99}],
            )
        with contextlib.redirect_stdout(io.StringIO()):
            result = metrics.summary()
        self.assertAlmostEqual(result["online_map_50_95"], 1.0)
        self.assertEqual(result["online_map_source"], "global_coco_trajectory")
        coco = result["online_coco_metrics"]
        self.assertAlmostEqual(coco["AP50"], 1.0)
        self.assertAlmostEqual(coco["AP75"], 1.0)
        self.assertAlmostEqual(coco["AR_max100"], 1.0)
        self.assertEqual(coco["images"], 2)
        self.assertEqual(coco["ground_truth_boxes"], 2)
        self.assertEqual(coco["detections"], 2)

    def test_real_env_reports_system_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "catalog.json"
            catalog.write_text(json.dumps([{"name": "model.pt", "mAP": .5, "latency_ms": 3.0}]))
            env = RealDeployEnv(_FakePool(), {
                "num_nodes": 1,
                "num_models": 1,
                "tick_delay_seconds": 0.0,
                "frames_per_dispatch": 2,
                "model_catalog_path": str(catalog),
                "sla_latency_ms": 0.0001,
            })
            env.runner = _FakeRunner()
            env.reset()
            env.dispatch(0, 0)
            next_state, reward, _, info = env.tick()
            self.assertEqual(info["violation"], 1.0)
            self.assertEqual(info["energy_per_frame_mj"], 10.0)
            self.assertEqual(info["completed_frames"], 2)
            self.assertGreater(abs(next_state["performance_matrix"]).sum(), 0.0)
            self.assertLess(info["pressure"], 1.0)
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            summary = env.evaluation_summary()
            self.assertEqual(summary["sla_violation_rate_pct"], 100.0)
            self.assertEqual(summary["energy_per_frame_mj"], 10.0)


if __name__ == "__main__":
    unittest.main()
