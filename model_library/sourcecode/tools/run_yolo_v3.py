#!/usr/bin/env python3
"""Complete the three-family raw portfolio, accepting only full-val-qualified models."""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))

import torch
from model_library.pruning.local import RawDetector, profile, macs, save_candidate
from model_library.pruning.yolo_v3 import (CONFIG, FAMILIES, initialize, evaluate, fingerprint,
    replay, quality, sha256, write_json, now, load_original)
from model_library.pruning.yolo_v3_search import search, choose_spread
from model_library.pruning.yolo_v3_throughput import calibrate


def latency(model):
    device = next(model.parameters()).device
    example = torch.rand(1, 3, 640, 640, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            model(example)
        torch.cuda.synchronize()
        measurements = []
        for _ in range(30):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            model(example)
            b.record()
            b.synchronize()
            measurements.append(a.elapsed_time(b))
    return {"batch": 1, "input_size": 640, "precision": "strict FP32", "samples_ms": measurements,
            "median_ms": __import__('statistics').median(measurements), "scope": "PyTorch network forward only, no image decode; not TensorRT deployment latency"}


def original_maps(operations, original_shapes):
    maps = {name: {"in": list(range(v[0])), "out": list(range(v[1]))} for name, v in original_shapes.items()}
    for operation in operations:
        removals = {}
        for dep in operation["dependencies"]:
            removals.setdefault((dep["module"], dep["direction"]), set()).update(dep["indices"])
            shape = original_shapes[dep["module"]]
            if len(shape) > 2 and shape[0] == shape[1] == shape[2]:
                removals.setdefault((dep["module"], "in"), set()).update(dep["indices"])
                removals.setdefault((dep["module"], "out"), set()).update(dep["indices"])
        for (name, direction), indices in removals.items():
            maps[name][direction] = [value for i, value in enumerate(maps[name][direction]) if i not in indices]
    return maps


def family(portfolio, record):
    model_id = record["model_id"]
    baseline = evaluate(portfolio, model_id, portfolio / record["copy"], record["checkpoint_sha256"], model_id + "__p00")
    if not quality(baseline):
        raise ValueError("Original model failed quality gate; check pipeline before pruning")
    result = search(portfolio, record)
    policy_path = portfolio / "manifests/full_val_execution_policy.json"
    policy = json.loads(policy_path.read_text()) if policy_path.exists() else {}
    remaining_path = portfolio / "manifests/remaining_yolo_execution_policy.json"
    remaining = json.loads(remaining_path.read_text()) if remaining_path.exists() else {}
    if model_id in remaining.get("families", []):
        policy = calibrate(portfolio, record)
        write_json(portfolio / "experiments" / model_id / "resolved_execution_policy.json", policy)
    validation_batch = int(policy.get("batch_size", CONFIG["batch_sizes"][model_id])) if policy.get("model_id") == model_id else CONFIG["batch_sizes"][model_id]
    anchors = choose_spread(result["accepted"], CONFIG["max_anchors_per_family"], result["base_macs"], result["baseline_probe"]["AP50_95"])
    materialized = []
    run = portfolio / "experiments" / model_id
    original_model = load_original(portfolio, record, "cpu")
    original_shapes = {"network." + name: (m.in_channels, m.out_channels, m.groups) for name, m in original_model.named_modules() if isinstance(m, torch.nn.Conv2d)}
    base_parameters = sum(p.numel() for p in original_model.parameters())
    del original_model
    pool = [dict(row, candidate_id=f"c{index:02d}", model_id=model_id) for index, row in enumerate(anchors, 1)]
    initial = choose_spread(pool, 9, result["base_macs"], result["baseline_probe"]["AP50_95"])
    write_json(run / "selection_plan.json", {
        "source": "already_accepted_search_candidates", "selected_candidates": [r["candidate_id"] for r in initial],
        "validation_order": [r["candidate_id"] for r in reversed(initial)],
        "fallback_pool": [r["candidate_id"] for r in pool],
        "materialization": "on demand; deepest full val before replaying remaining candidates",
        "planned": [{"candidate": r["candidate_id"], "search_attempt": r["attempt"],
                     "macs_reduction": r["actual_macs_reduction"], "probe_AP50_95": r["probe"]["AP50_95"]} for r in initial],
        "created_at": now()})

    def materialize(row):
        candidate_id = row["candidate_id"]
        folder = run / "candidates"
        folder.mkdir(exist_ok=True)
        path = folder / (candidate_id + ".pt")
        metadata = path.with_suffix(".json")
        if metadata.exists():
            item = json.loads(metadata.read_text())
            assert sha256(path) == item["checkpoint_sha256"]
            assert item["state_fingerprint"] == row["state_fingerprint"]
            if not any(r["candidate_id"] == candidate_id for r in materialized):
                materialized.append(item)
            return item
        write_json(portfolio / "activity.json", {"status": "replaying_original_weights", "model_id": model_id, "candidate": candidate_id, "updated_at": now()})
        view, example = replay(portfolio, record, row["operations_from_original"])
        assert fingerprint(view.network) == row["state_fingerprint"], "Replay differs from raw search weights/buffers"
        measured = latency(view.network)
        saved = save_candidate(view, path, {"raw_only": True, "gradient_updates": 0,
                                "bn_recalibration": False, "original_sha256": record["checkpoint_sha256"]}, example)
        item = {"candidate_id": candidate_id, "model_id": model_id, "checkpoint": str(path.relative_to(portfolio)),
                "checkpoint_sha256": saved["checkpoint_sha256"], "macs": row["macs"], "parameters": row["parameters"],
                "probe": row["probe"], "actual_macs_reduction": row["actual_macs_reduction"],
                "state_fingerprint": row["state_fingerprint"], "independent_original_replay_verified": True,
                "operations_from_original": row["operations_from_original"],
                "original_channel_maps": original_maps(row["operations_from_original"], original_shapes),
                "batch1_diagnostic_latency": measured, "original_sha256": record["checkpoint_sha256"],
                "save_reload_verified": True, "formal_validation": "pending"}
        write_json(metadata, item)
        materialized.append(item)
        write_json(run / "candidate_inventory.json", {"model_id": model_id, "candidates": materialized})
        del view, example
        gc.collect()
        torch.cuda.empty_cache()
        return item

    checked, eligible = {}, list(pool)
    range_revisions = []
    max_checks = CONFIG["required_pruned_levels"] + CONFIG["max_extra_full_checks"]
    if policy.get("model_id") == model_id and policy.get("validate_all_initial_nine"):
        if policy.get("require_deepest_first"):
            deepest = materialize(initial[-1])
            metrics = evaluate(portfolio, model_id, portfolio / deepest["checkpoint"],
                               deepest["checkpoint_sha256"], model_id + "__" + deepest["candidate_id"],
                               batch_size=validation_batch)
            deepest.update(formal_validation="passed" if quality(metrics) else "failed_quality_gate", full_val_metrics=metrics)
            write_json(run / "candidates" / (deepest["candidate_id"] + ".json"), deepest)
        # Generate only the nine requested checkpoints, with no concurrent
        # evaluation during latency measurement. Completed full val is reused.
        ready = [materialize(r) for r in reversed(initial)]
        replacements = {r["candidate_id"]: r for r in ready}
        eligible = [replacements.get(r["candidate_id"], r) for r in eligible]
        jobs = int(policy["concurrent_jobs"])
        if not 1 <= jobs <= 4:
            raise ValueError("Validation concurrency must be between 1 and 4")
        running = {r["candidate_id"] for r in ready}

        def activity():
            write_json(portfolio / "activity.json", {"status": "parallel_full_validation", "model_id": model_id,
                       "concurrent_jobs": jobs, "pending_or_running": sorted(running),
                       "completed": sorted(checked), "batch_size_per_job": validation_batch,
                       "updated_at": now()})

        activity()
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = {executor.submit(evaluate, portfolio, model_id, portfolio / r["checkpoint"],
                       r["checkpoint_sha256"], model_id + "__" + r["candidate_id"],
                       activity_path=run / "full_val_activity" / (r["candidate_id"] + ".json"),
                       batch_size=validation_batch): r for r in ready}
            for future in as_completed(futures):
                row = futures[future]
                metrics = future.result()
                passed = quality(metrics)
                checked[row["candidate_id"]] = {"passed": passed, "metrics": metrics,
                    "validation": "validation/" + model_id + "__" + row["candidate_id"]}
                row.update(formal_validation="passed" if passed else "failed_quality_gate", full_val_metrics=metrics)
                write_json(run / "candidates" / (row["candidate_id"] + ".json"), row)
                write_json(run / "quality_checks.json", checked)
                running.remove(row["candidate_id"])
                activity()
        write_json(run / "requested_nine_full_val.json", {"status": "complete",
            "requested_candidates": [r["candidate_id"] for r in initial], "checks": checked,
            "all_requested_evaluated_even_if_quality_failed": True, "concurrent_jobs": jobs,
            "finished_at": now()})
        failures = [r for r in eligible if r["candidate_id"] in checked and not checked[r["candidate_id"]]["passed"]]
        if failures:
            cutoff = max(r["macs"] for r in failures)
            eligible = [r for r in eligible if r["macs"] > cutoff]
            range_revisions.append({"failed_candidates": [r["candidate_id"] for r in failures],
                                    "remaining": [r["candidate_id"] for r in eligible]})
            write_json(run / "range_revision_01.json", range_revisions[-1])
    # Check the deepest anchor first, so collapsed deep candidates cannot enter
    # the advertised final grid. Failed proposals are retained as diagnostics.
    while eligible and len(checked) < max_checks:
        desired = choose_spread(eligible, 9, result["base_macs"], result["baseline_probe"]["AP50_95"])
        pending = sorted([r for r in desired if r["candidate_id"] not in checked], key=lambda r: r["macs"])
        if not pending:
            break
        planned_row = pending[0]
        row = materialize(planned_row)
        eligible = [row if r["candidate_id"] == row["candidate_id"] else r for r in eligible]
        tag = model_id + "__" + row["candidate_id"]
        metrics = evaluate(portfolio, model_id, portfolio / row["checkpoint"], row["checkpoint_sha256"], tag, batch_size=validation_batch)
        passed = quality(metrics)
        checked[row["candidate_id"]] = {"passed": passed, "metrics": metrics, "validation": "validation/" + tag}
        row["formal_validation"] = "passed" if passed else "failed_quality_gate"
        row["full_val_metrics"] = metrics
        write_json(run / "candidates" / (row["candidate_id"] + ".json"), row)
        write_json(run / "quality_checks.json", checked)
        if not passed:
            # Reduce the admissible compression range, rather than searching
            # even deeper after a full-val failure.
            eligible = [r for r in eligible if r["macs"] > row["macs"]]
            if len(range_revisions) >= 2:
                break
            range_revisions.append({"failed_candidate": row["candidate_id"], "remaining": [r["candidate_id"] for r in eligible]})
            write_json(run / f"range_revision_{len(range_revisions):02d}.json", range_revisions[-1])
    passed = [r for r in eligible if checked.get(r["candidate_id"], {}).get("passed")]
    selected = choose_spread(passed, 9, result["base_macs"], result["baseline_probe"]["AP50_95"])
    final = [{"model_id": model_id, "level": 0, "checkpoint": record["copy"],
              "checkpoint_sha256": record["checkpoint_sha256"], "macs": result["base_macs"],
              "parameters": base_parameters, "metrics": baseline, "validation": f"validation/{model_id}__p00",
              "status": "complete", "kind": "original_byte_identical", "gradient_updates": 0}]
    previous_macs = result["base_macs"]
    for level, row in enumerate(selected, 1):
        assert row["macs"] < previous_macs
        gap = (previous_macs - row["macs"]) / result["base_macs"]
        previous_macs = row["macs"]
        dest = portfolio / "models" / f"{model_id}__p{level:02d}__raw.pt"
        if dest.exists():
            assert sha256(dest) == row["checkpoint_sha256"]
        else:
            shutil.copy2(portfolio / row["checkpoint"], dest)
        check = checked[row["candidate_id"]]
        assert quality(check["metrics"])
        final.append({"model_id": model_id, "level": level, "checkpoint": str(dest.relative_to(portfolio)),
                      "checkpoint_sha256": row["checkpoint_sha256"], "source_candidate": row["candidate_id"],
                      "macs": row["macs"], "parameters": row["parameters"], "metrics": check["metrics"],
                      "validation": check["validation"], "actual_macs_reduction": row["actual_macs_reduction"],
                      "mac_gap_from_previous": gap, "preferred_gap_met": gap >= .005 - 1e-6,
                      "batch1_diagnostic_latency": row["batch1_diagnostic_latency"], "status": "complete",
                      "kind": "physical_raw_no_recovery", "gradient_updates": 0, "bn_recalibration": False,
                      "independent_original_replay_verified": True})
    summary = {"model_id": model_id, "status": "complete" if len(final) == 10 else "partial_quality_or_range_shortfall",
               "models": final, "full_val_checks": len(checked) + 1,
               "search_stop_reason": result["stop_reason"], "preferred_accuracy_coverage": "not_guaranteed",
               "metrics_used_for_acceptance": "full canonical val; not an untouched test set",
               "finished_at": now(), "required_models": 10, "actual_models": len(final)}
    summary["range_revisions"] = range_revisions
    write_json(run / "final_manifest.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--wait-for-seeds", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    p = args.portfolio
    if args.wait_for_seeds:
        while True:
            state_file = p / "seed_status.json"
            seed = json.loads(state_file.read_text()) if state_file.exists() else {}
            if seed.get("status") == "complete":
                break
            if seed.get("status") == "failed":
                raise RuntimeError("Seed validation failed; inspect before proceeding")
            time.sleep(5)
    records = initialize(p, args.old)
    lock = (p / "gpu_queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = p / "run_status.json"
    state = {"status": "running", "pid": os.getpid(), "started_at": now(), "families": [],
             "gradient_updates": 0, "bn_recalibration": False, "required_models": 30}
    if status_path.exists():
        if not args.resume:
            raise FileExistsError("Existing run; inspect before explicit resume")
        old_state = json.loads(status_path.read_text())
        if old_state["status"] not in ("failed", "partial_quality_or_range_shortfall", "paused_by_user_for_selection"):
            raise ValueError("Do not resume a running or completed queue")
        state["resumed_from"] = old_state
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        write_json(status_path, state)
        for model_id in FAMILIES:
            state["current_model"] = model_id
            write_json(status_path, state)
            manifest = p / "experiments" / model_id / "final_manifest.json"
            if manifest.exists():
                summary = json.loads(manifest.read_text())
            else:
                summary = family(p, next(r for r in records if r["model_id"] == model_id))
            state["families"].append(summary)
            state["completed_models"] = sum(len(f["models"]) for f in state["families"])
            write_json(status_path, state)
        state["status"] = "complete" if state["completed_models"] == 30 else "partial_quality_or_range_shortfall"
        write_json(p / "final_inventory.json", {"status": state["status"], "models": [m for f in state["families"] for m in f["models"]],
                   "gradient_updates": 0, "bn_recalibration": False, "quality_thresholds": {"AP50_95": .1, "AR_max100": .2}})
    except Exception:
        state.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        state["updated_at"] = now()
        write_json(status_path, state)


if __name__ == "__main__":
    main()
