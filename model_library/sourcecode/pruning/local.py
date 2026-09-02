"""Dependency-aware local candidate generation with real detection-loss Taylor scores.

Local artifacts are explicitly unfinetuned and not COCO/TRT validated. A raw-head
view traces every train-time consumer, while reported convolution/linear MACs
count the deployed one-to-one YOLO branch only. No original checkpoint is saved.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from torch import nn
import torch_pruning as tp


class RawDetector(nn.Module):
    def __init__(self, model, model_id):
        super().__init__()
        self.network = model
        self.model_id = model_id

    def features_yolo(self, x):
        saved = []
        for module in self.network.model[:-1]:
            if module.f != -1:
                x = saved[module.f] if isinstance(module.f, int) else [x if j == -1 else saved[j] for j in module.f]
            x = module(x)
            saved.append(x if module.i in self.network.save else None)
        head = self.network.model[-1]
        return [saved[j] if j != -1 else x for j in head.f]

    def forward(self, x):
        if self.model_id.endswith("_ssd"):
            features = self.network.detector.backbone(x)
            return self.network.detector.head(list(features.values()))
        features = self.features_yolo(x)
        head = self.network.model[-1]
        # Both branches deliberately remain attached here, so dependency tracing
        # sees every consumer. The actual task loss below preserves detach.
        return {"one2many": head.forward_head(features, **head.one2many),
                "one2one": head.forward_head(features, **head.one2one)}


def convolutions(view):
    return {name: module for name, module in view.named_modules() if isinstance(module, nn.Conv2d)}


def protected_outputs(view):
    """Protect static splits, task dimensions, attention and residual interfaces."""
    protected = set()
    convs = convolutions(view)
    protected.add(next(iter(convs.values())))
    for name, module in view.named_modules():
        kind = type(module).__name__
        if kind in {"C2f", "C3k2", "C2", "C2fCIB"}:
            protected.add(module.cv1.conv)
        if kind in {"C2PSA", "PSA", "Attention", "PSABlock"}:
            protected.update(m for m in module.modules() if isinstance(m, nn.Conv2d))
        if view.model_id == "resnet50_ssd" and kind == "Bottleneck":
            protected.add(module.conv3)
            if module.downsample is not None:
                protected.update(m for m in module.downsample.modules() if isinstance(m, nn.Conv2d))
    if view.model_id.endswith("_ssd"):
        protected.update(m for m in view.network.detector.head.modules() if isinstance(m, nn.Conv2d))
    else:
        head = view.network.model[-1]
        for branch in (head.cv2, head.cv3, head.one2one_cv2, head.one2one_cv3):
            for sequence in branch:
                protected.add(sequence[-1])
    return protected


def raw_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from raw_tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from raw_tensors(child)


def assert_finite(value):
    if not all(torch.isfinite(t).all().item() for t in raw_tensors(value)):
        raise ValueError("Non-finite model output")


def shapes(value):
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, dict):
        return {k: shapes(v) for k, v in value.items()}
    return [shapes(v) for v in value]


def profile(view, example):
    spatial, handles = {}, []
    for name, module in view.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            def hook(m, inputs, output, key=name):
                spatial[key] = math.prod(output.shape[2:]) if isinstance(m, nn.Conv2d) else output.numel() // m.out_features
            handles.append(module.register_forward_hook(hook))
        elif type(module).__name__ == "Attention" and all(hasattr(module, key) for key in ("num_heads", "key_dim", "head_dim")):
            def attention_hook(m, inputs, output, key=name):
                tokens = math.prod(inputs[0].shape[2:])
                spatial["attention_matmul:" + key] = m.num_heads * tokens * tokens * (m.key_dim + m.head_dim)
            handles.append(module.register_forward_hook(attention_hook))
    try:
        with torch.no_grad():
            result = view(example)
            assert_finite(result)
    finally:
        for handle in handles:
            handle.remove()
    excluded = set()
    if not view.model_id.endswith("_ssd"):
        head = view.network.model[-1]
        excluded.update(m for branch in (head.cv2, head.cv3) for m in branch.modules())
    return spatial, excluded


def macs(view, spatial, excluded):
    total = sum(value for name, value in spatial.items() if name.startswith("attention_matmul:"))
    for name, module in view.named_modules():
        if module in excluded or name not in spatial:
            continue
        if isinstance(module, nn.Conv2d):
            total += spatial[name] * module.out_channels * (module.in_channels // module.groups) * math.prod(module.kernel_size)
        elif isinstance(module, nn.Linear):
            total += spatial[name] * module.in_features * module.out_features
    return int(total)


def group_savings(view, group, graph, spatial, excluded):
    changes = {}
    names = {m: n for n, m in view.named_modules()}
    for dep, indices in group:
        module = dep.target.module
        if not isinstance(module, nn.Conv2d) or module in excluded:
            continue
        counts = changes.setdefault(module, [set(), set()])
        counts[0 if graph.is_out_channel_pruning_fn(dep.handler) else 1].update(indices)
    saved = 0
    for module, (out_indices, in_indices) in changes.items():
        old = module.out_channels * (module.in_channels // module.groups)
        if module.groups == module.in_channels == module.out_channels:
            new = module.out_channels - len(out_indices)
        elif module.groups == 1:
            new = (module.out_channels - len(out_indices)) * (module.in_channels - len(in_indices))
        else:
            return 0  # Only standard and true depthwise dependencies supported.
        saved += spatial[names[module]] * math.prod(module.kernel_size) * (old - new)
    return saved


def safe_group(group, graph, protected, minimum=16):
    if not graph.check_pruning_group(group):
        return False
    for dep, indices in group:
        module = dep.target.module
        if isinstance(module, nn.Conv2d):
            width = module.out_channels if graph.is_out_channel_pruning_fn(dep.handler) else module.in_channels
            if any(index < 0 or index >= width for index in indices):
                return False
            if module.groups not in (1, module.in_channels) or (module.groups != 1 and module.out_channels != module.in_channels):
                return False
            if graph.is_out_channel_pruning_fn(dep.handler):
                if module in protected or module.out_channels - len(set(indices)) < minimum:
                    return False
        # Unwrapped per-channel parameters require explicit reconstruction rules.
        if isinstance(module, nn.Parameter):
            return False
    return True


def graph_for(view, example):
    for parameter in view.parameters():
        parameter.requires_grad_(True)
    view.eval()
    return tp.DependencyGraph().build_dependency(view, example_inputs=example, verbose=False)


def group_importance(group, graph, scores):
    root_width = len(group[0].idxs)
    values = torch.zeros(root_width)
    counts = torch.zeros(root_width)
    for item in group:
        dep, indices = item
        module = dep.target.module
        if module not in scores or not graph.is_out_channel_pruning_fn(dep.handler):
            continue
        roots = item.root_idxs
        if roots is None or any(index is None for index in roots):
            continue
        importance = scores[module].cpu()
        importance = importance / importance.mean().clamp_min(1e-12)
        root_indices = torch.tensor(roots, dtype=torch.long)
        values.scatter_add_(0, root_indices, importance[indices])
        counts.scatter_add_(0, root_indices, torch.ones(len(indices)))
    if not counts.any():
        return None
    return values / counts.clamp_min(1)


def train_records(manifest, count, seed=42):
    records = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    if count <= 0:
        raise ValueError("count must be positive")
    if count > len(records):
        raise ValueError("cannot select more calibration records than the manifest contains")
    grouped = {}
    for record in records:
        grouped.setdefault(record["sequence"], []).append(record)
    rng = random.Random(seed)
    sequences = list(grouped)
    rng.shuffle(sequences)
    for sequence in sequences:
        rng.shuffle(grouped[sequence])
    selected = []
    offsets = {sequence: 0 for sequence in sequences}
    while len(selected) < count:
        for sequence in sequences:
            offset = offsets[sequence]
            if offset >= len(grouped[sequence]):
                continue
            selected.append(grouped[sequence][offset])
            offsets[sequence] = offset + 1
            if len(selected) == count:
                break
        else:
            if all(offsets[sequence] >= len(grouped[sequence]) for sequence in sequences):
                break
    if len(selected) != count:
        raise RuntimeError("failed to select the requested number of unique calibration records")
    return selected


def detection_loss(model, model_id, record, device, size):
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    with Image.open(record["image_path"]) as image:
        image = image.convert("RGB")
        if model_id.endswith("_ssd"):
            tensor = to_tensor(image).to(device)
            labels = record.get("labels", [1] * len(record["boxes"]))
            if len(labels) != len(record["boxes"]):
                raise ValueError("manifest labels/boxes length mismatch")
            target = {"boxes": torch.tensor(record["boxes"], device=device, dtype=torch.float32).reshape(-1, 4),
                      "labels": torch.tensor(labels, device=device, dtype=torch.long).reshape(-1)}
            if target["labels"].numel() and int(target["labels"].min()) < 1:
                raise ValueError("SSD foreground labels must be one-based")
            losses = model.loss_dict([tensor], [target])
            return sum(losses.values())
        import numpy as np
        from ultralytics.data.augment import LetterBox
        array = np.array(image)
        height, width = array.shape[:2]
        transformed = LetterBox(new_shape=(size, size), auto=False)(image=array)
        tensor = to_tensor(transformed).unsqueeze(0).to(device)
        ratio = min(size / height, size / width)
        left = round((size - round(width * ratio)) / 2 - .1)
        top = round((size - round(height * ratio)) / 2 - .1)
        boxes = torch.tensor(record["boxes"], device=device, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 0::2] = boxes[:, 0::2] * ratio + left
        boxes[:, 1::2] = boxes[:, 1::2] * ratio + top
        xywh = torch.cat(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), 1) / size
        labels = record.get("labels", [1] * len(record["boxes"]))
        if len(labels) != len(record["boxes"]):
            raise ValueError("manifest labels/boxes length mismatch")
        class_ids = torch.tensor(labels, device=device, dtype=torch.float32).reshape(-1, 1) - 1
        if class_ids.numel() and float(class_ids.min()) < 0:
            raise ValueError("YOLO manifest labels must be one-based")
        batch = {"img": tensor, "batch_idx": torch.zeros(len(boxes), device=device),
                 "cls": class_ids, "bboxes": xywh}
        if isinstance(model.args, dict):
            model.args = SimpleNamespace(**model.args)
        # BN remains eval during importance scoring; only Detect takes its
        # actual training path, including the original one2one detach.
        head = model.model[-1]
        previous = head.training
        head.training = True
        try:
            loss, _ = model.loss(batch)
            return loss.sum()
        finally:
            head.training = previous


def taylor_scores(view, records, device, size):
    scores, handles = {}, []
    for module in convolutions(view).values():
        def capture(m, inputs, output):
            if not output.requires_grad:
                return
            activation = output.detach().clone()
            def accumulate(gradient):
                value = (activation * gradient).abs().mean(dim=(0, 2, 3)).detach().cpu()
                scores[m] = scores.get(m, torch.zeros_like(value)) + value
            output.register_hook(accumulate)
        handles.append(module.register_forward_hook(capture))
    losses = []
    view.eval()
    try:
        for record in records:
            view.zero_grad(set_to_none=True)
            loss = detection_loss(view.network, view.model_id, record, device, size)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite real detection loss")
            loss.backward()
            losses.append(float(loss.detach()))
    finally:
        for handle in handles:
            handle.remove()
        view.zero_grad(set_to_none=True)
    if not scores or not any(s.sum() > 0 for s in scores.values()):
        raise ValueError("No task-loss Taylor gradients; refusing magnitude fallback")
    return scores, losses


def available_roots(view, protected):
    return [(name, module) for name, module in convolutions(view).items()
            if module not in protected and module.groups == 1 and module.out_channels > 16]


def estimate_capacity(view, example):
    """Structure-only pilot, discarded after estimating the safe compression ceiling."""
    trial = copy.deepcopy(view)
    spatial, excluded = profile(trial, example)
    baseline = macs(trial, spatial, excluded)
    graph = graph_for(trial, example)
    protected = protected_outputs(trial)
    operations = 0
    for name, module in available_roots(trial, protected):
        width = module.out_channels
        remove = ((width - 16) // 8) * 8
        if remove <= 0:
            continue
        group = graph.get_pruning_group(module, tp.prune_conv_out_channels, list(range(remove)))
        if safe_group(group, graph, protected) and group_savings(trial, group, graph, spatial, excluded) > 0:
            group.prune()
            operations += 1
    with torch.no_grad():
        assert_finite(trial(example))
    floor = macs(trial, spatial, excluded)
    result = {"baseline_conv_linear_macs": baseline, "safe_floor_conv_linear_macs": floor,
              "feasible_reduction": 1 - floor / baseline, "operations": operations}
    del graph, trial
    gc.collect()
    return result


def prune_round(view, example, scores, target_macs, spatial, excluded, progress):
    graph = graph_for(view, example)
    protected = protected_outputs(view)
    roots = available_roots(view, protected)
    ranked = []
    # Start with shallow roots; expand to deeper roots when necessary to reach
    # the requested budget. Within the active region use task/FLOPs scores.
    prefix = max(1, math.ceil(len(roots) * min(1, .25 + progress)))
    for order, (name, module) in enumerate(roots):
        full = graph.get_pruning_group(module, tp.prune_conv_out_channels, list(range(module.out_channels)))
        # A full group is used only for ranking; reject paths crossing a fixed
        # output or an unsupported split mapping before indexing Taylor vectors.
        incompatible = False
        for dep, indices in full:
            member = dep.target.module
            if isinstance(member, nn.Conv2d):
                outgoing = graph.is_out_channel_pruning_fn(dep.handler)
                width = member.out_channels if outgoing else member.in_channels
                if (outgoing and member in protected) or any(i < 0 or i >= width for i in indices):
                    incompatible = True
                    break
        if incompatible:
            continue
        importance = group_importance(full, graph, scores)
        if importance is None:
            continue
        count = min(((module.out_channels - 16) // 8) * 8, max(8, int(module.out_channels * .1) // 8 * 8))
        indices = importance.argsort(stable=True)[:count].tolist()
        group = graph.get_pruning_group(module, tp.prune_conv_out_channels, indices)
        if not safe_group(group, graph, protected):
            continue
        saving = group_savings(view, group, graph, spatial, excluded)
        if saving > 0:
            ranked.append((order >= prefix, float(importance[indices].mean()) / saving, name, module, indices))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    history, touched = [], set()
    for _, score, name, module, indices in ranked:
        if macs(view, spatial, excluded) <= target_macs:
            break
        # A coupled operation can invalidate other roots' original channel indices.
        if module in touched:
            continue
        group = graph.get_pruning_group(module, tp.prune_conv_out_channels, indices)
        if not safe_group(group, graph, protected):
            continue
        before = macs(view, spatial, excluded)
        affected = []
        for dep, idxs in group:
            if graph.is_out_channel_pruning_fn(dep.handler):
                touched.add(dep.target.module)
            if isinstance(dep.target.module, nn.Conv2d):
                affected.append(str(dep))
        group.prune()
        after = macs(view, spatial, excluded)
        if after >= before:
            raise ValueError("Physical pruning did not lower deployed convolution/linear MACs")
        history.append({"root": name, "indices": indices, "score": score,
                        "before_macs": before, "after_macs": after, "dependencies": affected})
    if not history:
        raise ValueError("No safe task-scored pruning group can achieve the next budget")
    with torch.no_grad():
        assert_finite(view(example))
    return history


def model_spec(view):
    modules = {}
    for name, module in view.network.named_modules():
        if isinstance(module, nn.Conv2d):
            modules[name] = {"type": "Conv2d", "in_channels": module.in_channels,
                             "out_channels": module.out_channels, "groups": module.groups,
                             "kernel_size": list(module.kernel_size), "stride": list(module.stride),
                             "padding": list(module.padding), "dilation": list(module.dilation),
                             "bias": module.bias is not None}
        elif isinstance(module, nn.BatchNorm2d):
            modules[name] = {"type": "BatchNorm2d", "num_features": module.num_features,
                             "eps": module.eps, "momentum": module.momentum}
    return {"format": "aldpm_physical_module_v1", "model_id": view.model_id,
            "reconstruction": "Trusted torch.load(weights_only=False) of model object; structure embedded, verify SHA first",
            "modules": modules}


def save_candidate(view, path, metadata, example):
    from model_library.tools.prepare_pruning_portfolio import sha256
    if path.exists():
        raise FileExistsError(path)
    view.zero_grad(set_to_none=True)
    if hasattr(view.network, "criterion"):
        delattr(view.network, "criterion")
    device = next(view.parameters()).device
    with torch.no_grad():
        expected = [t.detach().cpu() for t in raw_tensors(view(example))]
    view.network.cpu()
    spec = model_spec(view)
    torch.save({"format": "aldpm_physical_module_v1", "model_id": view.model_id,
                "model": view.network, "model_spec": spec, "metadata": metadata}, path)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    replay = RawDetector(restored["model"].eval().to(device), view.model_id)
    with torch.no_grad():
        actual = [t.detach().cpu() for t in raw_tensors(replay(example))]
    if len(actual) != len(expected):
        raise ValueError("Reload changed output structure")
    for first, second in zip(expected, actual):
        torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-4)
    view.network.to(device)
    del restored, replay, actual, expected
    gc.collect()
    return {"checkpoint_sha256": sha256(path), "bytes": path.stat().st_size,
            "save_reload_verified": True, "save_reload_comparison_device": str(device), "model_spec": spec}
