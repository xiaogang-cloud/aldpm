from pathlib import Path
import tempfile
import unittest

from model_library.sourcecode.tools.watch_miotcd_training_completion import inspect_completion


class WatchMiotcdTrainingCompletionTest(unittest.TestCase):
    def fixture(self, root: Path, epoch: int, console_text: str):
        config = root / "config.yaml"
        config.write_text("training:\n  epochs: 30\n")
        console = root / "console.log"
        console.write_text(console_text)
        run = root / "run"
        (run / "weights").mkdir(parents=True)
        (run / "weights/best.pt").write_bytes(b"best")
        (run / "weights/last.pt").write_bytes(b"last")
        (run / "results.csv").write_text(
            "epoch,metrics/mAP50-95(B)\n" +
            "\n".join(f"{value},0.5" for value in range(1, epoch + 1)) + "\n"
        )
        return config, console, run

    def test_planned_epoch_completion_is_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, console, run = self.fixture(root, 30, "Starting training for 30 epochs...\n")
            result = inspect_completion("yolo26_mnv4", config, console, run)
            self.assertTrue(result["success"])
            self.assertTrue(result["normal_completion"])
            self.assertEqual(result["last_completed_epoch"], 30)

    def test_premature_exit_is_not_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, console, run = self.fixture(root, 10, "Starting training for 30 epochs...\n")
            result = inspect_completion("yolo26_effv2s", config, console, run)
            self.assertFalse(result["success"])

    def test_complete_early_stopping_tail_is_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            text = ("Starting training for 30 epochs...\nEarlyStopping: stopped\n"
                    "Validating run/weights/best.pt...\nResults saved to run\n")
            config, console, run = self.fixture(root, 24, text)
            result = inspect_completion("yolo26_mnv4", config, console, run)
            self.assertTrue(result["success"])
            self.assertTrue(result["early_stopping_completion"])

    def test_terminal_error_overrides_epoch_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, console, run = self.fixture(
                root, 30, "Starting training for 30 epochs...\nTraceback (most recent call last)\n"
            )
            result = inspect_completion("yolo26_effv2s", config, console, run)
            self.assertFalse(result["success"])
            self.assertTrue(result["terminal_errors"])


if __name__ == "__main__":
    unittest.main()
