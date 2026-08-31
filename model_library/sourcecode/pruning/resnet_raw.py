"""Raw ResNet bottleneck pruning with fixed residual interfaces and SSD head."""
import copy
import math
import torch
from torch import nn
import torch_pruning as tp
from model_library.pruning.local import (
    convolutions, graph_for, group_importance, group_savings, profile, macs, safe_group,
)
from model_library.pruning.yolo_v3 import fingerprint, probe_accept, quality


def roots(view):
    allowed = set()
    for block in view.modules():
        if type(block).__name__ == 'Bottleneck' and hasattr(block, 'conv3'):
            allowed.update((block.conv1, block.conv2))
    return {n: m for n, m in convolutions(view).items() if m in allowed}


def valid(view, group, graph, widths, cap):
    internal = set(roots(view).values())
    if not safe_group(group, graph, set(convolutions(view).values()) - internal):
        return False
    names = {m: n for n, m in view.named_modules()}
    head = set(view.network.detector.head.modules())
    for dep, indices in group:
        member = dep.target.module
        if member in head:
            return False
        if isinstance(member, nn.Conv2d) and graph.is_out_channel_pruning_fn(dep.handler):
            if member.out_channels - len(set(indices)) < math.ceil(widths[names[member]] * (1 - cap) - 1e-9):
                return False
    return True


def proposal(parent, example, scores_by_name, widths, cap, budget, banned=()):
    trial = copy.deepcopy(parent)
    spatial, excluded = profile(trial, example)
    target = macs(trial, spatial, excluded) - budget
    scores = {n: s.clone() for n, s in scores_by_name.items()}
    operations = []
    for _ in range(128):
        remainder = macs(trial, spatial, excluded) - target
        if remainder <= 0:
            break
        graph = graph_for(trial, example)
        names = {m: n for n, m in trial.named_modules()}
        by_module = {m: scores[n] for n, m in convolutions(trial).items() if n in scores}
        choices = []
        for name, conv in roots(trial).items():
            if name in banned:
                continue
            maximum = min(max(1, int(widths[name] * .05)),
                          conv.out_channels - math.ceil(widths[name] * (1 - cap) - 1e-9))
            if maximum < 1:
                continue
            full = graph.get_pruning_group(conv, tp.prune_conv_out_channels, list(range(conv.out_channels)))
            importance = group_importance(full, graph, by_module)
            if importance is None:
                continue
            ranked = importance.argsort(stable=True).tolist()
            for count in sorted({1, min(4, maximum), min(8, maximum), maximum}, reverse=True):
                indices = sorted(ranked[:count])
                group = graph.get_pruning_group(conv, tp.prune_conv_out_channels, indices)
                if not valid(trial, group, graph, widths, cap):
                    continue
                saving = group_savings(trial, group, graph, spatial, excluded)
                if 0 < saving <= remainder:
                    choices.append((float(importance[indices].mean()) / saving, name, indices, group, saving))
                    break
        if not choices:
            break
        _, name, indices, group, saving = min(choices, key=lambda item: (item[0], item[1]))
        deps, removed = [], {}
        for dep, ix in group:
            module = dep.target.module
            if isinstance(module, nn.Conv2d):
                outgoing = graph.is_out_channel_pruning_fn(dep.handler)
                key = names[module]
                deps.append({'module': key, 'direction': 'out' if outgoing else 'in', 'indices': list(ix)})
                if outgoing:
                    removed.setdefault(key, set()).update(ix)
        before = macs(trial, spatial, excluded)
        group.prune()
        after = macs(trial, spatial, excluded)
        assert before - after == saving
        for key, ix in removed.items():
            if key in scores:
                scores[key] = scores[key][[i for i in range(len(scores[key])) if i not in ix]]
        operations.append({'root': name, 'indices': indices, 'dependencies': deps,
                           'before_macs': before, 'after_macs': after})
    return trial, operations, macs(trial, spatial, excluded)


def replay(view, operations, example, widths):
    spatial, excluded = profile(view, example)
    for op in operations:
        graph = graph_for(view, example)
        group = graph.get_pruning_group(convolutions(view)[op['root']], tp.prune_conv_out_channels, op['indices'])
        assert valid(view, group, graph, widths, .5)
        assert macs(view, spatial, excluded) == op['before_macs']
        group.prune()
        assert macs(view, spatial, excluded) == op['after_macs']
    return view
