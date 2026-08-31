import pytest
from model_library.pruning.yolo_v3_throughput import compatible, select_configuration


def test_memory_budget_and_throughput_select_supported_configuration():
    measurements = [dict(batch_size=batch, peak_gpu_reserved_mib=memory, images_per_second=rate,
                         metric_equivalence_passed=True) for batch, memory, rate in
                    [(16, 3000, 100), (32, 6000, 150), (64, 9000, 170)]]
    measurements.append({"batch_size": 128, "status": "OOM"})
    result = select_configuration(measurements, 32768)
    assert result["batch_size"] == 32 and result["concurrent_jobs"] == 3
    assert result["estimated_memory_mib_with_margin"] <= 32768 * .85


def test_inaccurate_or_oversized_configuration_never_selected():
    with pytest.raises(RuntimeError):
        select_configuration([dict(batch_size=64, peak_gpu_reserved_mib=31000,
                                   images_per_second=999, metric_equivalence_passed=True)], 32768)
    with pytest.raises(RuntimeError):
        select_configuration([dict(batch_size=64, peak_gpu_reserved_mib=2000,
                                   images_per_second=999, metric_equivalence_passed=False)], 32768)


def test_near_equal_throughput_prefers_larger_useful_memory():
    rows = [dict(batch_size=batch, peak_gpu_reserved_mib=memory, images_per_second=rate,
                 metric_equivalence_passed=True) for batch, memory, rate in
            [(16, 1140, 148), (32, 2182, 143), (64, 4274, 141)]]
    selected = select_configuration(rows, 32607)
    assert selected["batch_size"] == 64 and selected["concurrent_jobs"] == 4
    assert selected["estimated_memory_mib_with_margin"] <= 32607 * .85


def test_batch_control_rejects_metric_or_dataset_drift():
    from model_library.pruning.yolo_v3 import FIELDS
    baseline = {k: .5 for k in FIELDS[:12]} | {"images": 1024, "ground_truth_boxes": 8000, "detections": 12000}
    assert compatible(baseline, baseline)[0]
    assert not compatible(baseline, baseline | {"AP50_95": .49})[0]
    assert not compatible(baseline, baseline | {"images": 1000})[0]
