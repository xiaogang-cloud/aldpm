"""Conservative YOLO internal-channel pruning; no head/interface reconstruction."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn
import torch_pruning as tp

from model_library.pruning.local import (
    RawDetector, convolutions, graph_for, group_importance, group_savings,
    macs, profile, safe_group,
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def shape_signature(model):
    return {n: list(p.shape) for n, p in model.named_parameters()}


def internal_channels(view):
    """Whitelist block internals, leaving every external/residual width intact."""
    roots, allowed = set(), set()
    for name, block in view.named_modules():
        kind = type(block).__name__
        if kind == "Bottleneck" and hasattr(block, "cv1") and hasattr(block.cv1, "conv"):
            roots.add(block.cv1.conv)
            allowed.add(block.cv1.conv)
        elif kind == "C3k":
            # C3k has no fixed chunk size: both hidden branches may narrow,
            # while cv3's output and enclosing C3k2 split stay unchanged.
            roots.update((block.cv1.conv, block.cv2.conv))
            allowed.update((block.cv1.conv, block.cv2.conv))
            for inner in block.m.modules():
                if type(inner).__name__ == "Bottleneck":
                    allowed.add(inner.cv2.conv)
        elif kind == "UniversalInvertedResidual":
            roots.add(block.pw_exp.conv)
            allowed.add(block.pw_exp.conv)
            allowed.update(m for m in block.dw_mid.modules() if isinstance(m, nn.Conv2d))
        elif kind == "EdgeResidual" and ".m.1." not in name:
            roots.add(block.conv_exp)
            allowed.add(block.conv_exp)
        elif kind == "FusedMBConv" and len(block.block) == 2:
            roots.add(block.block[0][0])
            allowed.add(block.block[0][0])
        elif kind == "MBConv" and len(block.block) == 4:
            roots.add(block.block[0][0])
            allowed.update((block.block[0][0], block.block[1][0], block.block[2].fc2))
    # Explicitly protect all head inputs and outputs, even when a dependency
    # group's root is outside the head.
    head = set(view.network.model[-1].modules())
    roots -= head
    allowed -= head
    return roots, allowed, head


def valid_group(view, group, graph, widths, cap=.20):
    _, allowed, head = internal_channels(view)
    protected = set(convolutions(view).values()) - allowed
    if not safe_group(group, graph, protected, minimum=16):
        return False
    for dep, indices in group:
        module = dep.target.module
        if module in head:
            return False
        if isinstance(module, nn.Conv2d) and graph.is_out_channel_pruning_fn(dep.handler):
            if module.out_channels - len(set(indices)) < widths[module] * (1 - cap):
                return False
    return True


def capacity(view, example, cap=.20):
    trial = copy.deepcopy(view)
    spatial, excluded = profile(trial, example)
    baseline = macs(trial, spatial, excluded)
    widths = {m: m.out_channels for m in convolutions(trial).values()}
    roots, _, _ = internal_channels(trial)
    for name, module in convolutions(trial).items():
        if module not in roots:
            continue
        count = min(int(widths[module] * cap), module.out_channels - 16)
        if count < 1:
            continue
        graph = graph_for(trial, example)
        group = graph.get_pruning_group(module, tp.prune_conv_out_channels, idxs=list(range(count)))
        if valid_group(trial, group, graph, widths, cap):
            group.prune()
    value = baseline - macs(trial, spatial, excluded)
    del trial
    torch.cuda.empty_cache()
    return value


def prune_to(view, example, scores, target, widths, spatial, excluded, base_macs, cap=.20):
    operations = []
    names = {m: n for n, m in view.named_modules()}
    while macs(view, spatial, excluded) > target:
        graph = graph_for(view, example)
        roots, _, _ = internal_channels(view)
        candidates = []
        budget = min(macs(view, spatial, excluded) - target, int(base_macs * .005))
        for name, module in convolutions(view).items():
            if module not in roots:
                continue
            maximum = min(int(widths[module] * .05),
                          module.out_channels - int(__import__('math').ceil(widths[module] * (1 - cap))))
            if maximum < 1:
                continue
            full = graph.get_pruning_group(module, tp.prune_conv_out_channels, idxs=list(range(module.out_channels)))
            importance = group_importance(full, graph, scores)
            if importance is None:
                continue
            ranked = importance.argsort().tolist()
            # Alignment is a preference, never permission to exceed a budget.
            sizes = sorted({1, min(4, maximum), min(8, maximum), maximum // 8 * 8}, reverse=True)
            for count in sizes:
                if count < 1:
                    continue
                indices = sorted(ranked[:count])
                group = graph.get_pruning_group(module, tp.prune_conv_out_channels, idxs=indices)
                if not valid_group(view, group, graph, widths, cap):
                    continue
                saving = group_savings(view, group, graph, spatial, excluded)
                if 0 < saving <= budget:
                    candidates.append((float(importance[indices].mean()) / saving, name, indices, group, saving))
                    break
        if not candidates:
            break
        _, name, indices, group, saving = min(candidates, key=lambda x: (x[0], x[1]))
        dependencies = []
        # Update cached Taylor vectors in exactly the same channel coordinates.
        removed = {}
        for dep, ix in group:
            m = dep.target.module
            if isinstance(m, nn.Conv2d):
                outgoing = graph.is_out_channel_pruning_fn(dep.handler)
                dependencies.append({"module": names[m], "direction": "out" if outgoing else "in", "indices": list(ix)})
                if outgoing and m in scores:
                    removed.setdefault(m, set()).update(ix)
        before = macs(view, spatial, excluded)
        group.prune()
        for m, indices_out in removed.items():
            keep = [i for i in range(len(scores[m])) if i not in indices_out]
            scores[m] = scores[m][keep]
        after = macs(view, spatial, excluded)
        if before - after != saving or after >= before:
            raise ValueError("MAC accounting mismatch")
        operations.append({"root": name, "indices": indices, "before_macs": before,
                           "after_macs": after, "dependencies": dependencies})
    return operations
