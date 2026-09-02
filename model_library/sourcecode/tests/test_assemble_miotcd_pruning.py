import json
import copy
from pathlib import Path
import tempfile
import unittest

from model_library.sourcecode.tools.assemble_miotcd_pruning import (
    FAMILY_ORDER,
    assemble,
    sha256,
)
from model_library.sourcecode.tools.verify_miotcd_pruning_archive import verify
from model_library.sourcecode.tools.update_miotcd_pruning_record import update_document


def metrics(ap=0.3):
    return {
        "AP50": 0.5, "AP50_95": ap, "AP75": 0.3,
        "AP_small": 0.2, "AP_medium": 0.3, "AP_large": 0.4,
        "AR_max1": 0.1, "AR_max10": 0.4, "AR_max100": 0.5,
        "AR_small": 0.3, "AR_medium": 0.4, "AR_large": 0.5,
        "images": 22000, "ground_truth_boxes": 67647, "detections": 12345,
    }


class AssembleMiotcdPruningTest(unittest.TestCase):
    def test_assembles_five_verified_ten_level_families(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            portfolio = root / "portfolio"
            (portfolio / "manifests").mkdir(parents=True)
            (portfolio / "manifests/data_verified.json").write_text("{}\n")
            (portfolio / "manifests/subsets.json").write_text("{}\n")
            (portfolio / "originals_manifest.json").write_text("{\"models\": []}\n")
            for model_id in FAMILY_ORDER:
                rows = []
                for level in range(10):
                    checkpoint = portfolio / "models" / f"{model_id}__p{level:02d}.pt"
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint.write_bytes(f"{model_id}-{level}".encode())
                    validation = portfolio / "validation" / f"{model_id}__p{level:02d}"
                    validation.mkdir(parents=True)
                    observed = metrics(0.3 - level * 0.005)
                    for name, value in {
                        "metrics.json": observed,
                        "performance.json": {"batch_size": 1},
                        "ground_truth.coco.json": {"annotations": []},
                        "detections.coco.json": [],
                    }.items():
                        (validation / name).write_text(json.dumps(value) + "\n")
                    rows.append({
                        "model_id": model_id, "level": level,
                        "checkpoint": str(checkpoint.relative_to(portfolio)),
                        "checkpoint_sha256": sha256(checkpoint), "bytes": checkpoint.stat().st_size,
                        "parameters": 1000 - level, "macs": 10000 - level * 100,
                        "actual_macs_reduction": level / 20,
                        "metrics": observed,
                        "validation": str(validation.relative_to(portfolio)),
                        "kind": "original_byte_identical" if level == 0 else "physical_raw_no_recovery",
                    })
                manifest = portfolio / "families" / model_id / "final_manifest.json"
                manifest.parent.mkdir(parents=True)
                manifest.write_text(json.dumps({"status": "complete", "models": rows}) + "\n")
                (manifest.parent / "status.json").write_text(json.dumps({"status": "complete"}) + "\n")
                (manifest.parent / "pruning_history.json").write_text("{\"rounds\": []}\n")

            output = root / "delivery"
            result = assemble(portfolio, output)
            self.assertEqual(result["models"], 50)
            delivered = json.loads((output / "manifest.json").read_text())
            self.assertEqual(delivered["model_count"], 50)
            self.assertIn("README.md", delivered["files"])
            self.assertIn("models/README.md", delivered["files"])
            self.assertIn("unification_verification.json", delivered["files"])
            unified = json.loads((output / "unification_verification.json").read_text())
            self.assertEqual(unified["models"], 50)
            self.assertTrue(unified["all_AP50_95_at_least_0_20"])
            self.assertEqual(len(delivered["provenance"]["pipeline_sources"]), 8)
            self.assertIn("provenance/portfolio/originals_manifest.json", delivered["files"])
            self.assertEqual(len(list((output / "models").glob("*.pt"))), 50)
            self.assertTrue(all(value >= 0.2 for value in result["p09_AP50_95"].values()))
            verified = verify(output, "cpu", skip_forward=True)
            self.assertEqual(verified["status"], "verified")
            self.assertEqual(verified["models"], 50)

            verification = root / "archive_verification_local.json"
            verification.write_text(json.dumps(verified) + "\n")
            remote_verified = copy.deepcopy(verified)
            remote_verified["archive"] = "/remote/model_library/miotcd_pruning_models_final_20260901"
            remote_verified["full_checkpoint_forward_verification"] = True
            for check in remote_verified["checks"]:
                check["forward_verified"] = True
            forward_verification = root / "archive_verification_remote_forward.json"
            forward_verification.write_text(json.dumps(remote_verified) + "\n")
            docs = root / "docs"
            docs.mkdir()
            document = docs / "实验数据-MIO-TCD.md"
            document.write_text(
                "# MIO-TCD\n\n"
                "## 1. 数据\n\n固定口径。\n\n"
                "## 2. 完整 COCO validation 总表\n\n旧表。\n\n"
                "## 3. ResNet\n\n原记录。\n\n"
                "## 4. VGG\n\n原记录。\n\n"
                "## 5. Native\n\n原记录。\n\n"
                "## 6. 待完整 validation\n\n等待。\n\n"
                "## 7. 文件保留规则\n\n保留。\n"
            )
            update_document(document, output, verification, forward_verification)
            first = document.read_text()
            update_document(document, output, verification, forward_verification)
            self.assertEqual(document.read_text(), first)
            self.assertEqual(first.count("<!-- MIO-TCD-PRUNING:BEGIN -->"), 1)
            self.assertEqual(first.count("<!-- MIO-TCD-PRUNING:END -->"), 1)
            self.assertEqual(first.count(" P09]"), 5)
            self.assertIn("MobileNetV4 + YOLO26 best.pt / P00", first)
            self.assertIn("全部 50 档", first)
            self.assertIn("](../delivery/models/", first)
            self.assertNotIn("../aldpm/", first)


if __name__ == "__main__":
    unittest.main()
