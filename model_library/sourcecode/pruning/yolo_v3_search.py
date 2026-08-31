"""Small raw-only proposals with empirical rejection and per-group cap expansion."""
from __future__ import annotations

import copy
import gc
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch_pruning as tp

from model_library.pruning.local import (RawDetector, convolutions, graph_for, group_importance,
    group_savings, profile, macs, taylor_scores, save_candidate, assert_finite)
from model_library.pruning.yolo_v2 import internal_channels, valid_group, shape_signature
from model_library.pruning.yolo_v3 import (CONFIG, fingerprint, probe_accept, evaluate,
    write_json, now, load_original, sha256)


def allowed(group, graph, view, original_widths, caps):
    names = {m: n for n, m in view.named_modules()}
    widths = {m: original_widths[n] for n, m in convolutions(view).items()}
    if not valid_group(view, group, graph, widths, cap=.5):
        return False
    for dep, indices in group:
        m = dep.target.module
        if isinstance(m, nn.Conv2d) and graph.is_out_channel_pruning_fn(dep.handler):
            n = names[m]
            if m.out_channels - len(set(indices)) < math.ceil(original_widths[n] * (1 - caps[n]) - 1e-9):
                return False
    return True


def extend_options(view, example, scores, widths, caps, banned):
    """Only open one coupled internal group at a time, pending a real probe."""
    graph = graph_for(view, example)
    names = {m: n for n, m in view.named_modules()}
    roots = internal_channels(view)[0]
    options = []
    for name, m in convolutions(view).items():
        if m not in roots or name in banned or caps[name] >= .5:
            continue
        new_cap = next(x for x in CONFIG["layer_caps"] if x > caps[name] + 1e-9)
        score = scores.get(name)
        if score is None:
            continue
        idx = int(score.argmin())
        group = graph.get_pruning_group(m, tp.prune_conv_out_channels, idxs=[idx])
        proposal = dict(caps)
        touched = []
        for dep, ix in group:
            member = dep.target.module
            if isinstance(member, nn.Conv2d) and graph.is_out_channel_pruning_fn(dep.handler):
                key = names[member]
                proposal[key] = max(proposal[key], new_cap)
                touched.append(key)
        if allowed(group, graph, view, widths, proposal):
            normalized = float(score[idx] / score.mean().clamp_min(1e-12))
            options.append((normalized, name, proposal, touched))
    return sorted(options, key=lambda x: (x[0], x[1]))


def proposal(view, example, scores_by_name, widths, caps, budget, banned=(), roots_only=None):
    """Return a copy and operations; the accepted parent never changes."""
    trial = copy.deepcopy(view)
    spatial, excluded = profile(trial, example)
    before_total = macs(trial, spatial, excluded)
    target = before_total - budget
    scores = {m: scores_by_name[n].clone() for n, m in convolutions(trial).items() if n in scores_by_name}
    names = {m: n for n, m in trial.named_modules()}
    ops = []
    for _ in range(256):
        remainder = macs(trial, spatial, excluded) - target
        if remainder <= 0:
            break
        graph = graph_for(trial, example)
        roots = internal_channels(trial)[0]
        choices = []
        for name, m in convolutions(trial).items():
            if m not in roots or name in banned or (roots_only is not None and name not in roots_only):
                continue
            maximum = min(int(widths[name] * .05),
                          m.out_channels - math.ceil(widths[name] * (1 - caps[name]) - 1e-9))
            if maximum < 1:
                continue
            full = graph.get_pruning_group(m, tp.prune_conv_out_channels, idxs=list(range(m.out_channels)))
            importance = group_importance(full, graph, scores)
            if importance is None:
                continue
            ranked = importance.argsort().tolist()
            sizes = sorted({1, min(4, maximum), min(8, maximum), maximum // 8 * 8}, reverse=True)
            for count in sizes:
                if count <= 0:
                    continue
                indices = sorted(ranked[:count])
                group = graph.get_pruning_group(m, tp.prune_conv_out_channels, idxs=indices)
                if not allowed(group, graph, trial, widths, caps):
                    continue
                saving = group_savings(trial, group, graph, spatial, excluded)
                if 0 < saving <= remainder:
                    choices.append((float(importance[indices].mean()) / saving, name, indices, group, saving))
                    break
        if not choices:
            break
        _, name, indices, group, saving = min(choices, key=lambda x: (x[0], x[1]))
        dependencies, removed = [], {}
        for dep, ix in group:
            m = dep.target.module
            if isinstance(m, nn.Conv2d):
                outgoing = graph.is_out_channel_pruning_fn(dep.handler)
                dependencies.append({"module": names[m], "direction": "out" if outgoing else "in", "indices": list(ix)})
                if outgoing and m in scores:
                    removed.setdefault(m, set()).update(ix)
        before = macs(trial, spatial, excluded)
        group.prune()
        after = macs(trial, spatial, excluded)
        assert before - after == saving
        for m, removed_indices in removed.items():
            scores[m] = scores[m][[i for i in range(len(scores[m])) if i not in removed_indices]]
        ops.append({"root": name, "indices": indices, "dependencies": dependencies,
                    "before_macs": before, "after_macs": after})
    return trial, ops, macs(trial, spatial, excluded)


def search(portfolio, original):
    model_id = original["model_id"]
    run = portfolio / "experiments" / model_id
    run.mkdir(parents=True, exist_ok=True)
    status_path = run / "search_status.json"
    if status_path.exists():
        prior = json.loads(status_path.read_text())
        if prior["status"] == "complete":
            return prior
        raise RuntimeError("An incomplete search must be inspected before resuming")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    view = RawDetector(load_original(portfolio, original, "cuda:0"), model_id).eval()
    example = torch.rand(1, 3, 640, 640, device="cuda:0")
    spatial, excluded = profile(view, example)
    base = macs(view, spatial, excluded)
    widths = {n: m.out_channels for n, m in convolutions(view).items()}
    caps = {n: .2 for n in widths}
    head_signature = shape_signature(view.network.model[-1])
    records = list(map(json.loads, (portfolio / "manifests/score.jsonl").read_text().splitlines()))
    baseline = evaluate(portfolio, model_id, portfolio / original["copy"], original["checkpoint_sha256"], model_id + "__baseline_probe", formal=False)
    state = {"status": "running", "model_id": model_id, "original_sha256": original["checkpoint_sha256"],
             "base_macs": base, "baseline_probe": baseline, "started_at": now(), "accepted": [],
             "rejected": [], "cap_expansions": [], "steps": [], "gradient_updates": 0, "bn_recalibration": False}
    write_json(status_path, state)
    history, previous, banned = [], baseline, set()
    step_fraction, consecutive_rejections = .005, 0
    scores_by_name = None
    terminal_reason = "proposal_budget_reached"
    for attempt in range(1, 141):
        spatial, excluded = profile(view, example)
        current = macs(view, spatial, excluded)
        limit = CONFIG["initial_macs_limits"][model_id]
        if 1 - current / base >= limit - .0001:
            terminal_reason = "initial_search_limit_reached"
            break
        write_json(portfolio / "activity.json", {"status": "scoring_or_pruning", "model_id": model_id,
                   "attempt": attempt, "accepted": len(state["accepted"]), "actual_macs_reduction": 1 - current / base, "updated_at": now()})
        if scores_by_name is None:
            view.requires_grad_(True)
            before = fingerprint(view.network)
            scores, losses = taylor_scores(view, records, "cuda:0", 640)
            assert fingerprint(view.network) == before, "Taylor scoring changed weights or BN buffers"
            names = {m: n for n, m in view.named_modules()}
            scores_by_name = {names[m]: score for m, score in scores.items()}
            del scores
            if hasattr(view.network, "criterion"):
                delattr(view.network, "criterion")
        budget = min(int(base * step_fraction), max(0, int(current - base * (1 - limit))))
        trial, ops, actual = proposal(view, example, scores_by_name, widths, caps, budget, banned)
        expansion = None
        next_caps = caps
        if not ops:
            del trial
            options = extend_options(view, example, scores_by_name, widths, caps, banned)
            if not options:
                terminal_reason = "safe_internal_capacity_exhausted"
                break
            _, root, next_caps, touched = options[0]
            trial, ops, actual = proposal(view, example, scores_by_name, widths, next_caps, budget, banned, {root})
            expansion = {"root": root, "cap": next_caps[root], "coupled_outputs": touched}
            if not ops:
                banned.add(root)
                del trial
                continue
        assert actual < current and current - actual <= budget
        assert shape_signature(trial.network.model[-1]) == head_signature
        with torch.no_grad():
            assert_finite(trial.network(example))
        trial_dir = run / "trials"
        trial_dir.mkdir(exist_ok=True)
        path = trial_dir / f"t{attempt:03d}.pt"
        row = {"attempt": attempt, "macs": actual, "parameters": sum(p.numel() for p in trial.parameters()),
               "actual_macs_reduction": 1 - actual / base, "new_operations": ops,
               "operations_from_original": history + ops, "state_fingerprint": fingerprint(trial.network),
               "cap_expansion": expansion, "max_step_fraction": step_fraction,
               "taylor_images": len(records), "scoring_state_unchanged": True,
               "taylor_losses": losses,
               "checkpoint": str(path.relative_to(portfolio))}
        saved = save_candidate(trial, path, {"model_id": model_id, "raw_only": True, "original_sha256": original["checkpoint_sha256"]}, example)
        row["checkpoint_sha256"] = saved["checkpoint_sha256"]
        metrics = evaluate(portfolio, model_id, path, saved["checkpoint_sha256"], f"{model_id}__trial_{attempt:03d}", formal=False)
        passed, reason = probe_accept(previous, metrics, baseline)
        row.update(probe=metrics, accepted=passed, decision=reason)
        if passed:
            history += ops
            del view
            view = trial
            previous = metrics
            caps = next_caps
            if expansion:
                state["cap_expansions"].append(expansion)
            state["accepted"].append(row)
            consecutive_rejections = 0
            step_fraction = .005
            scores_by_name = None
            # Successful proposals are reproducible from their original-weight
            # operation trace; avoid retaining >100 large transient checkpoints.
            path.unlink()
            row["checkpoint_retention"] = "reconstructable_from_original_trace"
        else:
            state["rejected"].append(row)
            row["checkpoint_retention"] = "retained_failed_proposal"
            del trial
            consecutive_rejections += 1
            step_fraction = max(.00125, step_fraction / 2)
            if consecutive_rejections >= 3:
                banned.update(op["root"] for op in ops)
                if expansion:
                    banned.add(expansion["root"])
                consecutive_rejections = 0
                step_fraction = .005
            if len(state["rejected"]) >= 12:
                terminal_reason = "rejection_budget_reached"
                write_json(trial_dir / f"t{attempt:03d}.json", row)
                break
        write_json(trial_dir / f"t{attempt:03d}.json", row)
        state["steps"].append({"attempt": attempt, "accepted": passed, "reason": reason,
                               "macs": actual, "AP50_95": metrics["AP50_95"], "AR100": metrics["AR_max100"]})
        state["updated_at"] = now()
        write_json(status_path, state)
        print(json.dumps({"model_id": model_id, "attempt": attempt, "accepted": passed,
                          "MAC_reduction": 1 - actual / base, "probe_AP": metrics["AP50_95"],
                          "reason": reason, "cap_expansion": expansion}), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    state.update(status="complete", stop_reason=terminal_reason, finished_at=now())
    write_json(status_path, state)
    del view
    gc.collect()
    torch.cuda.empty_cache()
    return state


def choose_spread(rows, count, base_macs, baseline_ap):
    """Select distinct costs, spreading over the observed MAC/AP curve."""
    rows = sorted(rows, key=lambda r: -r["macs"])
    if count <= 0:
        return []
    if count == 1:
        return rows[:1]
    unique = []
    for r in rows:
        if not unique or unique[-1]["macs"] != r["macs"]:
            unique.append(r)
    if len(unique) <= count:
        return unique
    chosen = [unique[0], unique[-1]]
    span = max((unique[0]["macs"] - unique[-1]["macs"]) / base_macs, .001)
    ap_values = [r["probe"]["AP50_95"] for r in unique]
    ap_span = max(max(ap_values) - min(ap_values), .05 * baseline_ap)
    while len(chosen) < count:
        remaining = [r for r in unique if all(r["macs"] != c["macs"] for c in chosen)]
        def distance(r):
            return min(((r["macs"] - c["macs"]) / base_macs / span) ** 2 +
                       ((r["probe"]["AP50_95"] - c["probe"]["AP50_95"]) / ap_span) ** 2 for c in chosen)
        chosen.append(max(remaining, key=distance))
    return sorted(chosen, key=lambda r: -r["macs"])
