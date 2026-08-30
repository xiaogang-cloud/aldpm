import os
import torch
import torch.nn as nn
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms
from thop import profile

# 导入你的模型结构 (必须保证 detector.py 在同级目录下)
from detector import LightWeightCarDetector

# 兼容较新版本 PyTorch 的安全加载
try:
    torch.serialization.add_safe_globals([LightWeightCarDetector])
except AttributeError:
    pass

# =============================================================
# 1. 真实量化核心逻辑：FP16 Wrapper & INT8 FX 模式
# =============================================================

class FP16ConvWrapper(nn.Module):
    """
    真实 FP16 包装器：将权重真实转换为半精度，前向传播时自动处理数据类型转换。
    """
    def __init__(self, conv_layer):
        super(FP16ConvWrapper, self).__init__()
        # 将原有卷积层的物理权重真正转为 float16
        self.conv = conv_layer.half()

    def forward(self, x):
        # 输入转为 half -> 经过 FP16 卷积计算 -> 输出转回 float 避免下一层报错
        return self.conv(x.half()).float()

def _get_module_by_path(model, path):
    parts = path.split('.')
    obj = model
    for p in parts:
        obj = getattr(obj, p)
    return obj


def _set_module_by_path(model, path, new_module):
    parts = path.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def create_real_fp16_model(base_weight_path, target_layers, save_path):
    print(f">>> [1/2] 正在生成真实 FP16 局部量化模型 | 目标层: {target_layers}")
    model = LightWeightCarDetector(pretrained=False)
    model.load_state_dict(torch.load(base_weight_path, map_location='cpu'))

    for name, module in model.named_modules():
        if name in target_layers and isinstance(module, nn.Conv2d):
            _set_module_by_path(model, name, FP16ConvWrapper(module))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model, save_path)
    print(f"  - FP16 模型已保存至: {save_path}")
    return save_path

def calibrate_model(model, test_images_root, num_images=50):
    """用于 INT8 静态量化的校准过程 (运行少量真实图片以统计 Min/Max 分布)"""
    print(f"  - 开始 INT8 激活分布校准 (Calibration)，抽取 {num_images} 张图片...")
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((416, 416)),
        transforms.ToTensor()
    ])

    count = 0
    with torch.no_grad():
        for root, _, files in os.walk(test_images_root):
            for file in files:
                if file.lower().endswith(('.jpg', '.png')):
                    img_path = os.path.join(root, file)
                    img = Image.open(img_path).convert("RGB")
                    img_tensor = transform(img).unsqueeze(0)
                    model(img_tensor)  # 仅前向传播收集分布
                    count += 1
                    if count >= num_images:
                        return

def create_real_int8_model(base_weight_path, target_layers, test_images_root, save_path):
    print(f">>> [1/2] 正在生成真实 INT8 (FX) 局部量化模型 | 目标层: {target_layers}")
    import torch.ao.quantization.quantize_fx as quantize_fx
    from torch.ao.quantization import QConfigMapping, get_default_qconfig

    model = LightWeightCarDetector(pretrained=False)
    model.load_state_dict(torch.load(base_weight_path, map_location='cpu'))
    model.eval()

    # 1. 配置 FX 局部量化映射
    qconfig_mapping = QConfigMapping().set_global(None)
    qconfig = get_default_qconfig("x86")  # PC CPU (x86) 默认后端
    for name, module in model.named_modules():
        if name in target_layers and isinstance(module, nn.Conv2d):
            qconfig_mapping.set_module_name(name, qconfig)

    # 2. 准备插入 Observer 的校准图
    example_inputs = (torch.randn(1, 3, 416, 416),)
    prepared_model = quantize_fx.prepare_fx(model, qconfig_mapping, example_inputs)

    # 3. 喂入真实数据校准
    calibrate_model(prepared_model, test_images_root, num_images=50)

    # 4. 转换为真实的 INT8 算子 (nn.quantized.Conv2d)
    quantized_model = quantize_fx.convert_fx(prepared_model)
    quantized_model.eval()
    quantized_model.to('cpu')

    # 5. 使用 TorchScript trace+freeze 保存，避免 torch.load 再走 FX 反追踪导致的报错
    with torch.no_grad():
        traced_model = torch.jit.trace(quantized_model, example_inputs)
        traced_model = torch.jit.freeze(traced_model)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        traced_model.save(save_path)

    print(f"  - INT8 模型已保存至: {save_path}")
    return save_path

# =============================================================
# 2. 评估逻辑 (IoU、解析XML、mAP/FLOPs/真实体积统计)
# =============================================================

def box_iou(box1, box2):
    inter_x1, inter_y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    inter_x2, inter_y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / (area1 + area2 - inter_area + 1e-6)

def parse_detrac_xml(xml_path):
    tree = ET.parse(xml_path)
    all_gt_boxes = {}
    for frame in tree.getroot().findall('frame'):
        frame_id = int(frame.get('num'))
        boxes = []
        target_list = frame.find('target_list')
        if target_list is not None:
            for target in target_list.findall('target'):
                box = target.find('box')
                boxes.append([
                    float(box.get('left')),
                    float(box.get('top')),
                    float(box.get('left')) + float(box.get('width')),
                    float(box.get('top')) + float(box.get('height'))
                ])
        all_gt_boxes[frame_id] = boxes
    return all_gt_boxes

def evaluate_quant_model(test_images_root, test_xml_root, model_path,
                         target_layers, quant_type, base_flops, base_params,
                         result_txt="quant_results.txt"):
    print(f">>> [2/2] 开始评估: {model_path}")

    # 获取真实的物理文件大小 (MB)
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)

    # 加载模型
    device = torch.device("cpu")
    if quant_type == "fp16" and torch.cuda.is_available():
        device = torch.device("cuda")

    if quant_type == "int8":
        model = torch.jit.load(model_path, map_location=device)
        model.eval()
    else:
        model = torch.load(model_path, map_location=device, weights_only=False)
        model.eval()

    transform = transforms.Compose([
        transforms.Resize((416, 416)),
        transforms.ToTensor()
    ])
    all_stats = []
    total_gts = 0
    sequences = sorted(os.listdir(test_images_root))

    for seq in sequences:
        seq_path = os.path.join(test_images_root, seq)
        xml_path = os.path.join(test_xml_root, f"{seq}.xml")
        if not os.path.exists(xml_path):
            continue

        gt_data = parse_detrac_xml(xml_path)
        img_names = sorted([f for f in os.listdir(seq_path) if f.lower().endswith(('.jpg', '.png'))])

        for i, img_name in enumerate(tqdm(img_names, desc=f"评估 Seq: {seq}", leave=False)):
            frame_id = i + 1
            orig_img = Image.open(os.path.join(seq_path, img_name)).convert("RGB")
            w_orig, h_orig = orig_img.size
            img_tensor = transform(orig_img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor)
                if isinstance(output, torch.Tensor):
                    if output.is_quantized:
                        output = output.dequantize()
                    output = output.float()
                else:
                    raise TypeError("模型输出必须是 Tensor")
                output = output.squeeze(0).cpu()

            confidences = torch.sigmoid(output[..., 0])
            indices = (confidences > 0.3).nonzero()  # conf_threshold

            preds = []
            for idx in indices:
                gy, gx = idx[0], idx[1]
                cx = (gx + torch.sigmoid(output[gy, gx, 1])) * 32 * (w_orig / 416)
                cy = (gy + torch.sigmoid(output[gy, gx, 2])) * 32 * (h_orig / 416)
                pw = torch.sigmoid(output[gy, gx, 3]) * 416 * (w_orig / 416)
                ph = torch.sigmoid(output[gy, gx, 4]) * 416 * (h_orig / 416)
                preds.append([cx - pw / 2, cy - ph / 2, cx + pw / 2,
                              cy + ph / 2, confidences[gy, gx].item()])

            preds = sorted(preds, key=lambda x: x[4], reverse=True)
            gts = gt_data.get(frame_id, [])
            total_gts += len(gts)

            matched_gts = [False] * len(gts)
            for p in preds:
                best_iou, match_idx = 0, -1
                for g_idx, g in enumerate(gts):
                    if matched_gts[g_idx]:
                        continue
                    iou = box_iou(p[:4], g)
                    if iou > best_iou:
                        best_iou, match_idx = iou, g_idx

                if best_iou >= 0.5:  # iou_threshold
                    all_stats.append((p[4], 1, 0))
                    matched_gts[match_idx] = True
                else:
                    all_stats.append((p[4], 0, 1))

    if len(all_stats) == 0:
        ap = 0.0
    else:
        all_stats.sort(key=lambda x: x[0], reverse=True)
        tp_cum = np.cumsum([x[1] for x in all_stats])
        fp_cum = np.cumsum([x[2] for x in all_stats])
        precision = tp_cum / (tp_cum + fp_cum + 1e-6)
        recall = tp_cum / (total_gts + 1e-6)
        ap = np.trapz(precision, recall)

    # 将结果写入日志
    with open(result_txt, "a", encoding="utf-8") as f:
        f.write(f"量化类型: {quant_type.upper()} | 局部量化层级: {target_layers}\n")
        f.write(f"参数数量: {base_params:.2f} M | 理论计算量: {base_flops:.2f} G MACs\n")
        f.write(f"落盘体积(物理内存占用): {file_size_mb:.2f} MB\n")
        f.write(f"准确率 (mAP@50): {ap:.4f}\n")
        f.write("-" * 50 + "\n")

    print("-" * 40)
    print(f"评估完成！类型: {quant_type.upper()} | 层: {target_layers}")
    print(f"硬盘真实占用体积: {file_size_mb:.2f} MB")
    print(f"mAP@50: {ap:.4f}")
    print("-" * 40)

# =============================================================
# 3. 主程序入口
# =============================================================
if __name__ == "__main__":
    BASE_WEIGHTS = "car_detector_epoch10.pth"
    LOG_FILE_NAME = "real_quant_eval_log.txt"

    TEST_IMAGES = r"archive\DETRAC-Images\DETRAC-Images"
    TEST_XML = r"archive\DETRAC-Test-Annotations-XML\DETRAC-Test-Annotations-XML"

    # 预计算 Baseline 的 Params 和 FLOPs
    print("正在计算 Baseline FP32 模型的 FLOPs 和 Params...")
    temp_model = LightWeightCarDetector(pretrained=False)
    dummy_input = torch.randn(1, 3, 416, 416)
    flops, params = profile(temp_model, inputs=(dummy_input,), verbose=False)
    BASE_FLOPS_G = flops / 1e9
    BASE_PARAMS_M = params / 1e6
    del temp_model

    # === 实验设计：量化敏感度探索 (ResNet-50 浅层到中层) ===
    EXPERIMENTS = [
        # {"layers": ["backbone.conv1"], "type": "fp16"},
        # {"layers": ["backbone.conv1"], "type": "int8"},
        # {"layers": ["backbone.conv1", "backbone.layer1.0.conv1", "backbone.layer1.0.conv2"], "type": "fp16"},
        # {"layers": ["backbone.conv1", "backbone.layer1.0.conv1", "backbone.layer1.0.conv2"], "type": "int8"},
        {"layers": ["backbone.conv1", "backbone.layer1.0.conv1", "backbone.layer1.0.conv2", "backbone.layer1.0.conv3",
                     "backbone.layer1.1.conv1", "backbone.layer1.1.conv2", "backbone.layer1.1.conv3",
                     "backbone.layer1.2.conv1", "backbone.layer1.2.conv2", "backbone.layer1.2.conv3",
                     "backbone.layer2.0.conv1", "backbone.layer2.0.conv2"], "type": "fp16"},
        {"layers": ["backbone.conv1", "backbone.layer1.0.conv1", "backbone.layer1.0.conv2", "backbone.layer1.0.conv3",
                     "backbone.layer1.1.conv1", "backbone.layer1.1.conv2", "backbone.layer1.1.conv3",
                     "backbone.layer1.2.conv1", "backbone.layer1.2.conv2", "backbone.layer1.2.conv3",
                     "backbone.layer2.0.conv1", "backbone.layer2.0.conv2"], "type": "int8"},
    ]

    for config in EXPERIMENTS:
        curr_layers = config["layers"]
        q_type = config["type"]

        print(f"\n{'=' * 60}")
        print(f"启动实验 -> 类型: {q_type.upper()} | 量化目标层: {curr_layers}")
        print(f"{'=' * 60}")

        layers_str = "_".join(s.replace("backbone.", "").replace(".", "_") for s in curr_layers)
        save_dir = os.path.join("model_archive", "real_quants")
        os.makedirs(save_dir, exist_ok=True)
        model_save_path = os.path.join(save_dir, f"model_{q_type}_layers_{layers_str}.pt")

        if q_type == "fp16":
            create_real_fp16_model(BASE_WEIGHTS, curr_layers, model_save_path)
        elif q_type == "int8":
            create_real_int8_model(BASE_WEIGHTS, curr_layers, TEST_IMAGES, model_save_path)
        else:
            raise ValueError(f"不支持的量化类型: {q_type}")

        evaluate_quant_model(
            test_images_root=TEST_IMAGES,
            test_xml_root=TEST_XML,
            model_path=model_save_path,
            target_layers=curr_layers,
            quant_type=q_type,
            base_flops=BASE_FLOPS_G,
            base_params=BASE_PARAMS_M,
            result_txt=LOG_FILE_NAME
        )
