import torch
import torchvision
import sys

print("python:", sys.version)
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)

torch.backends.quantized.engine = "fbgemm"
print("quantized engine:", torch.backends.quantized.engine)

model_path = r"D:\vgg-19\model_archive\real_quants\model_int8_layers_0_2.pt"

print("开始加载模型...")
model = torch.load(model_path, map_location="cpu")
print("加载成功")
print(type(model))
model.eval()

x = torch.randn(1, 3, 416, 416)
with torch.no_grad():
    y = model(x)
print("推理成功, output shape:", y.shape if hasattr(y, "shape") else type(y))