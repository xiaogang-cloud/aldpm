from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
import statistics
import time

import torch

from utils.system_metrics import LocalTegrastatsSampler, RequestTelemetry, SystemMetricsAccumulator


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def load_network(checkpoint: Path, model_id: str, device: torch.device):
    if not model_id.endswith("_ssd"):
        from model_library.compat import register_legacy_checkpoint_modules
        register_legacy_checkpoint_modules(model_id)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    network = saved.get("model")
    if network is None:
        raise ValueError("checkpoint does not contain a physical 'model' module")
    return network.float().to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Directly benchmark one fixed MCMC checkpoint")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--metrics-json", type=Path, help="canonical validation metrics.json")
    parser.add_argument("--flops-g", type=float, required=True)
    parser.add_argument("--sla-ms", type=float, default=100.0)
    parser.add_argument("--idle-power-mw", type=float, default=0.0)
    parser.add_argument("--power-sample-interval-ms", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("MCMC/outputs/direct_benchmark.json"))
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("runs must be positive and warmup nonnegative")
    device = torch.device(args.device)
    network = load_network(args.checkpoint, args.model_id, device)
    sample = torch.rand(1, 3, args.input_size, args.input_size, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(args.warmup):
            network(sample)
        synchronize(device)
        power_sampler = LocalTegrastatsSampler(args.power_sample_interval_ms)
        power_sampler.start()
        samples = []
        for _ in range(args.runs):
            synchronize(device)
            started = time.perf_counter()
            network(sample)
            synchronize(device)
            samples.append((time.perf_counter() - started) * 1000.0)
        measured_energy_mj = power_sampler.stop(args.idle_power_mw)
    if device.type == "cuda":
        memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
        memory_scope = "torch_cuda_max_memory_allocated"
    else:
        # On macOS ru_maxrss is bytes; this is process peak RSS, not allocator-only memory.
        memory_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        memory_scope = "process_peak_rss"
    validation = json.loads(args.metrics_json.read_text()) if args.metrics_json else {}
    accumulator = SystemMetricsAccumulator(args.sla_ms)
    latency_total = sum(samples)
    for index, latency_ms in enumerate(samples):
        request_energy = (
            measured_energy_mj * latency_ms / latency_total
            if measured_energy_mj is not None and latency_total > 0 else None
        )
        accumulator.record(RequestTelemetry(
            request_id=f"direct_{index}", e2e_latency_ms=latency_ms,
            inference_latency_ms=latency_ms, completed_frames=1,
            sla_ms=args.sla_ms, energy_mj=request_energy,
        ))
    system_metrics = accumulator.summary(include_coco=False)
    output = {
        "model_id": args.model_id,
        "checkpoint_path": str(args.checkpoint.resolve()),
        "device": str(device),
        "precision": "FP32",
        "batch_size": 1,
        "input_size": args.input_size,
        "warmup": args.warmup,
        "runs": args.runs,
        "map_50_95": validation.get("AP50_95"),
        "canonical_map_50_95": validation.get("AP50_95"),
        "online_map_50_95": None,
        "online_map_source": None,
        "latency_ms": statistics.mean(samples),
        "latency_p50_ms": statistics.median(samples),
        "latency_p95_ms": sorted(samples)[max(0, math.ceil(.95 * len(samples)) - 1)],
        "e2e_p95_ms": system_metrics["e2e_p95_ms"],
        "e2e_scope": "network_forward_only; use MCMC.evaluate_events for full request E2E",
        "sla_ms": args.sla_ms,
        "sla_violation_rate_pct": system_metrics["sla_violation_rate_pct"],
        "energy_per_frame_mj": system_metrics["energy_per_frame_mj"],
        "energy_scope": (
            "incremental_VDD_IN" if measured_energy_mj is not None and args.idle_power_mw > 0
            else "total_VDD_IN" if measured_energy_mj is not None else "unavailable"
        ),
        "flops_g": args.flops_g,
        "peak_memory_mib": memory_mib,
        "memory_scope": memory_scope,
        "latency_samples_ms": samples,
        "synthetic": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
