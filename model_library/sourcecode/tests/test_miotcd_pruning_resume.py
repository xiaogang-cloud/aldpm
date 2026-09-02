from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from model_library.sourcecode.tools.run_miotcd_pruning import (
    choose_spread,
    evaluation_paths,
    quarantine,
    scratch_cleanup,
    sha256,
)


class MiotcdPruningResumeTest(unittest.TestCase):
    def test_quarantine_preserves_incomplete_artifact_and_avoids_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "candidate.pt"
            first.write_bytes(b"first")
            with mock.patch("model_library.sourcecode.tools.run_miotcd_pruning.time.strftime",
                            return_value="20260901T200000"):
                preserved_first = quarantine(first, "orphan")
                self.assertEqual(preserved_first.name, "candidate.pt.orphan-20260901T200000")
                self.assertEqual(preserved_first.read_bytes(), b"first")

                first.write_bytes(b"second")
                preserved_second = quarantine(first, "orphan")
                self.assertEqual(preserved_second.name, "candidate.pt.orphan-20260901T200000-1")
                self.assertEqual(preserved_second.read_bytes(), b"second")

    def test_choose_spread_returns_nine_unique_monotonic_levels(self):
        rows = [
            {"candidate": index, "macs": 1000 - index * 25,
             "probe": {"AP50_95": 0.8 - index * 0.01}}
            for index in range(1, 19)
        ]
        selected = choose_spread(rows, 9, 1000)
        self.assertEqual(len(selected), 9)
        self.assertEqual(len({row["candidate"] for row in selected}), 9)
        self.assertEqual([row["macs"] for row in selected],
                         sorted((row["macs"] for row in selected), reverse=True))

    def test_formal_search_artifacts_use_scratch_and_cleanup_preserves_final(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            portfolio, scratch = root / "portfolio", root / "scratch"
            args = SimpleNamespace(portfolio=portfolio, scratch_root=scratch, model_id="vgg19_ssd")
            output, canonical = evaluation_paths(args, "vgg19_ssd__c01", formal=True)
            self.assertEqual(output, scratch.resolve() / "formal/vgg19_ssd/vgg19_ssd__c01")
            self.assertEqual(canonical, portfolio / "validation/vgg19_ssd__c01")

            run = portfolio / "families/vgg19_ssd"
            candidate_dir = scratch / "candidates/vgg19_ssd"
            probe_dir = scratch / "probes/vgg19_ssd__c01"
            output.mkdir(parents=True)
            candidate_dir.mkdir(parents=True)
            probe_dir.mkdir(parents=True)
            (candidate_dir / "c01.pt").write_bytes(b"temporary candidate")
            (output / "detections.coco.json").write_text("[]\n")
            (probe_dir / "metrics.json").write_text("{}\n")
            probe_log = scratch / "probes/vgg19_ssd__c01.log"
            probe_log.write_text("temporary probe log\n")
            canonical.parent.mkdir(parents=True)
            canonical.symlink_to(output, target_is_directory=True)
            run.mkdir(parents=True)
            (run / "candidates").symlink_to(candidate_dir, target_is_directory=True)

            rows = []
            for level in range(10):
                checkpoint = portfolio / "models" / f"vgg19_ssd__p{level:02d}.pt"
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_bytes(f"final-{level}".encode())
                validation = portfolio / "validation" / f"vgg19_ssd__p{level:02d}"
                validation.mkdir(parents=True)
                for name in ("metrics.json", "performance.json", "ground_truth.coco.json", "detections.coco.json"):
                    (validation / name).write_text("{}\n")
                rows.append({
                    "checkpoint": str(checkpoint.relative_to(portfolio)),
                    "checkpoint_sha256": sha256(checkpoint),
                    "validation": str(validation.relative_to(portfolio)),
                })
            (run / "final_manifest.json").write_text(json.dumps({"status": "complete", "models": rows}) + "\n")

            result = scratch_cleanup(args, run)
            self.assertTrue(result["enabled"])
            self.assertGreater(result["removed_bytes"], 0)
            self.assertFalse(candidate_dir.exists())
            self.assertFalse((scratch / "formal/vgg19_ssd").exists())
            self.assertFalse(probe_dir.exists())
            self.assertFalse(probe_log.exists())
            self.assertFalse(canonical.is_symlink())
            self.assertTrue((portfolio / "models/vgg19_ssd__p09.pt").is_file())
            self.assertTrue((portfolio / "validation/vgg19_ssd__p09/metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
