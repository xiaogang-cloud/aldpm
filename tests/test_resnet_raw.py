"""Structural safeguards tested on a small synthetic residual detector, not trained weights."""
from collections import OrderedDict
import torch
from torch import nn
from torchvision.models.resnet import Bottleneck
from model_library.pruning.local import RawDetector, convolutions, graph_for, profile, macs
from model_library.pruning.resnet_raw import roots, proposal, replay, fingerprint, probe_accept, quality, valid
import torch_pruning as tp


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1)
        self.block = Bottleneck(64, 16)

    def forward(self, x):
        return OrderedDict(feature=self.block(self.stem(x)))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Conv2d(64, 6, 1)

    def forward(self, features):
        return self.predict(features[0])


def test_internal_pruning_preserves_head_and_replays_exact_weights():
    torch.set_num_threads(2)
    model = nn.Module()
    model.detector = nn.Module()
    model.detector.backbone = Backbone()
    # Use 32 hidden channels so the 16-channel minimum still allows pruning.
    model.detector.backbone.block = Bottleneck(64, 32, downsample=nn.Sequential(nn.Conv2d(64,128,1),nn.BatchNorm2d(128)))
    model.detector.head = Head()
    model.detector.head.predict = nn.Conv2d(128,6,1)
    view = RawDetector(model, 'resnet50_ssd').eval()
    x = torch.randn(1,3,24,24)
    convs = convolutions(view)
    widths = {n:m.out_channels for n,m in convs.items()}
    scores = {n:torch.linspace(.1,1,m.out_channels) for n,m in convs.items()}
    parent = fingerprint(model)
    head = fingerprint(model.detector.head)
    spatial,excluded = profile(view,x);base = macs(view,spatial,excluded)
    trial,ops,reduced = proposal(view,x,scores,widths,.2,int(base*.1))
    assert ops and reduced < base and base-reduced <= int(base*.1)
    assert all(n.endswith(('conv1','conv2')) for n in roots(view))
    assert fingerprint(model)==parent and fingerprint(trial.network.detector.head)==head
    graph=graph_for(view,x)
    group=graph.get_pruning_group(model.detector.backbone.block.conv3,tp.prune_conv_out_channels,[0])
    assert not valid(view,group,graph,widths,.5)
    replay(view,ops,x,widths)
    assert fingerprint(view.network)==fingerprint(trial.network)
    torch.testing.assert_close(view(x),trial(x))


def test_probe_cliff_and_zero_accuracy_are_rejected():
    baseline={'AP50_95':.6,'AR_max100':.7}
    assert not probe_accept(baseline,{'AP50_95':0,'AR_max100':0},baseline)[0]
    assert not probe_accept(baseline,{'AP50_95':.5,'AR_max100':.7},baseline)[0]
    assert probe_accept(baseline,{'AP50_95':.59,'AR_max100':.69},baseline)[0]
    assert not quality({'AP50_95':.09,'AR_max100':.7})
