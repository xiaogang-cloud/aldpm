from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
import unittest


class PolicyCollapseGateTest(unittest.TestCase):
    def test_fixed_model_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.csv"
            path.write_text(
                "pressure,node_id,model_id,model_prob_0,model_prob_1\n"
                "0.1,0,0,0.9,0.1\n"
                "0.9,0,0,0.8,0.2\n"
            )
            result = subprocess.run(
                [
                    sys.executable, "tools/check_policy_collapse.py", str(path),
                    "--min-deterministic-models", "2",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_pressure_conditioned_models_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.csv"
            path.write_text(
                "pressure,node_id,model_id,model_prob_0,model_prob_1\n"
                "0.1,0,0,0.9,0.1\n"
                "0.9,1,1,0.1,0.9\n"
            )
            result = subprocess.run(
                [
                    sys.executable, "tools/check_policy_collapse.py", str(path),
                    "--min-deterministic-models", "2",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
