"""Independent original-channel and convolution-weight audit for raw candidates."""
import torch

from model_library.pruning.local import convolutions


def audit_channels(original, candidate, operations):
    source, actual = convolutions(original), convolutions(candidate)
    maps = {n: {"in": list(range(m.in_channels)), "out": list(range(m.out_channels))} for n, m in source.items()}
    for operation in operations:
        removals = {}
        for dep in operation["dependencies"]:
            key = dep["module"], dep["direction"]
            removals.setdefault(key, set()).update(dep["indices"])
            m = source[dep["module"]]
            # Torch-Pruning represents depthwise input/output slicing with a
            # single output handler. Both original-channel maps must follow it.
            if m.groups == m.in_channels == m.out_channels:
                removals.setdefault((dep["module"], "in"), set()).update(dep["indices"])
                removals.setdefault((dep["module"], "out"), set()).update(dep["indices"])
        for (name, direction), indices in removals.items():
            old = maps[name][direction]
            assert all(0 <= i < len(old) for i in indices)
            maps[name][direction] = [value for i, value in enumerate(old) if i not in indices]
    assert set(source) == set(actual)
    for name, original_conv in source.items():
        conv = actual[name]
        out_ids, in_ids = maps[name]["out"], maps[name]["in"]
        assert len(out_ids) == conv.out_channels and len(in_ids) == conv.in_channels, name
        expected = original_conv.weight.detach().cpu()[out_ids]
        if original_conv.groups == 1:
            expected = expected[:, in_ids]
        elif original_conv.groups == original_conv.in_channels == original_conv.out_channels:
            assert out_ids == in_ids and conv.groups == conv.in_channels == conv.out_channels
        else:
            assert out_ids == list(range(original_conv.out_channels)) and in_ids == list(range(original_conv.in_channels))
        assert torch.equal(expected, conv.weight.detach().cpu()), "Weight is not an exact original slice: " + name
        if original_conv.bias is not None:
            assert torch.equal(original_conv.bias.detach().cpu()[out_ids], conv.bias.detach().cpu()), name
    return {"status": "verified", "convolutions": len(actual), "original_channel_maps": maps,
            "all_convolution_weights_are_exact_original_slices": True,
            "depthwise_input_output_maps_coupled": True}
