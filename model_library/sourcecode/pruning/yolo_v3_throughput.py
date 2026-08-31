"""Calibrate original-model batch memory and FP32 metric stability before full val."""
import gc
import json
import subprocess

import torch

from model_library.pruning.yolo_v3 import evaluate, FIELDS, write_json, now


def compatible(reference, actual):
    errors = {key: abs(reference[key] - actual[key]) for key in FIELDS[:12]}
    return (max(errors.values()) <= 1e-4 and reference["images"] == actual["images"]
            and reference["ground_truth_boxes"] == actual["ground_truth_boxes"]
            and abs(reference["detections"] - actual["detections"]) <= max(2, reference["detections"] * .005)), errors


def select_configuration(measurements, total_mib):
    options = []
    for row in measurements:
        if not row.get("metric_equivalence_passed"):
            continue
        # Account for CUDA context, workspace changes in pruned shapes, and the
        # coordinating process. Do not allocate dummy tensors to inflate usage.
        per_job = row["peak_gpu_reserved_mib"] * 1.2 + 512
        jobs = min(4, int((total_mib * .85 - 1024) // per_job))
        if jobs < 1:
            continue
        options.append({"batch_size": row["batch_size"], "concurrent_jobs": jobs,
                        "estimated_memory_mib_with_margin": per_job * jobs + 1024,
                        "estimated_aggregate_images_per_second": row["images_per_second"] * jobs})
    if not options:
        raise RuntimeError("No validated batch configuration fits the memory safety budget")
    best_rate = max(r["estimated_aggregate_images_per_second"] for r in options)
    competitive = [r for r in options if r["estimated_aggregate_images_per_second"] >= best_rate * .9]
    # Short probes have warm-up noise. Honor the requested larger memory use
    # among configurations within 10% of the best estimated throughput.
    selected = max(competitive, key=lambda r: (r["estimated_memory_mib_with_margin"], r["batch_size"]))
    return selected | {"selection_rule": "maximize useful memory within 10% of best estimated throughput and the 85% safety budget"}


def calibrate(portfolio, record):
    gc.collect()
    torch.cuda.empty_cache()
    model_id = record["model_id"]
    output = portfolio / "experiments" / model_id / "throughput_calibration.json"
    if output.exists():
        saved = json.loads(output.read_text())
        if saved.get("status") == "complete":
            assert saved["original_sha256"] == record["checkpoint_sha256"]
            return saved["selected"]
        raise RuntimeError("Inspect incomplete throughput calibration before resuming")
    total_mib = torch.cuda.get_device_properties(0).total_memory / 1024**2
    state = {"status": "running", "model_id": model_id, "original_sha256": record["checkpoint_sha256"],
             "started_at": now(), "total_gpu_mib": total_mib, "measurements": [],
             "dataset": "fixed 1024-image train probe, not formal val", "batches": [16, 32, 64]}
    write_json(output, state)
    reference = None
    for batch in state["batches"]:
        tag = f"{model_id}__throughput_b{batch}"
        try:
            metrics = evaluate(portfolio, model_id, portfolio / record["copy"], record["checkpoint_sha256"],
                               tag, formal=False, batch_size=batch)
        except subprocess.CalledProcessError:
            log = portfolio / "experiments/probes" / (tag + ".log")
            message = log.read_text() if log.exists() else ""
            if "out of memory" not in message.lower():
                raise
            state["measurements"].append({"batch_size": batch, "status": "OOM", "log": str(log.relative_to(portfolio))})
            write_json(output, state)
            break
        if reference is None:
            reference = metrics
        passed, errors = compatible(reference, metrics)
        perf = json.loads((portfolio / "experiments/probes" / tag / "performance.json").read_text())
        assert perf["peak_gpu_reserved_mib"] > 0
        state["measurements"].append(dict(perf, metrics=metrics, metric_equivalence_passed=passed,
                                            absolute_metric_differences=errors))
        write_json(output, state)
    selected = select_configuration(state["measurements"], total_mib)
    selected.update(model_id=model_id, validate_all_initial_nine=True, require_deepest_first=True,
                    batch_source="original-model probe calibration", workers_per_job=4,
                    precision="strict FP32; TF32 disabled", estimated_throughput_is_not_measured_concurrent_throughput=True)
    state.update(status="complete", selected=selected, finished_at=now())
    write_json(output, state)
    print(json.dumps({"calibration": model_id, "selected": selected}), flush=True)
    return selected
