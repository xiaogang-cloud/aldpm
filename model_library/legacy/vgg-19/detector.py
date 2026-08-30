import torch
import torch.nn as nn
from nets.resnet import resnet50


class ResNet50Backbone(nn.Module):
    """ResNet-50 feature extractor (conv1 ~ layer4), outputs 2048-channel 13x13 feature map for 416x416 input."""

    def __init__(self, pretrained=True):
        super().__init__()
        base = resnet50(pretrained=pretrained)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class LightWeightCarDetector(nn.Module):
    def __init__(self, pretrained=True, quantized=False):
        super(LightWeightCarDetector, self).__init__()
        self.quantized = quantized

        if quantized:
            self.quant = torch.quantization.QuantStub()
            self.dequant = torch.quantization.DeQuantStub()

        self.backbone = ResNet50Backbone(pretrained=pretrained)

        self.detection_head = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 5, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, x):
        if self.quantized:
            x = self.quant(x)
        features = self.backbone(x)
        out = self.detection_head(features)
        out = out.permute(0, 2, 3, 1).contiguous()
        if self.quantized:
            out = self.dequant(out)
        return out


if __name__ == '__main__':
    model = LightWeightCarDetector(pretrained=False)
    dummy_input = torch.randn(1, 3, 416, 416)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")  # [1, 13, 13, 5]
