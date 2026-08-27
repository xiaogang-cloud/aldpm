import os
import torch
import torch.nn as nn
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms

from thop import profile

from detector import LightWeightCarDetector
from nets.resnet import Bottleneck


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


def _prune_bn(bn, keep_indices):
    num_keep = len(keep_indices)
    new_bn = nn.BatchNorm2d(num_keep)
    new_bn.weight.data = bn.weight.data[keep_indices].clone()
    new_bn.bias.data = bn.bias.data[keep_indices].clone()
    new_bn.running_mean.data = bn.running_mean.data[keep_indices].clone()
    new_bn.running_var.data = bn.running_var.data[keep_indices].clone()
    return new_bn


def _prune_conv_input(conv, keep_indices):
    """Prune a conv's input channels (for cascading after upstream output pruning)."""
    num_keep = len(keep_indices)
    new_conv = nn.Conv2d(num_keep, conv.out_channels,
                         kernel_size=conv.kernel_size,
                         stride=conv.stride, padding=conv.padding,
                         bias=(conv.bias is not None))
    new_conv.weight.data = conv.weight.data[:, keep_indices].clone()
    if conv.bias is not None:
        new_conv.bias.data = conv.bias.data.clone()
    return new_conv


def _prune_conv_output(conv, keep_indices):
    """Prune a conv's output channels."""
    num_keep = len(keep_indices)
    new_conv = nn.Conv2d(conv.in_channels, num_keep,
                         kernel_size=conv.kernel_size,
                         stride=conv.stride, padding=conv.padding,
                         bias=(conv.bias is not None))
    new_conv.weight.data = conv.weight.data[keep_indices].clone()
    if conv.bias is not None:
        new_conv.bias.data = conv.bias.data[keep_indices].clone()
    return new_conv


def _get_next_bottleneck_path(full_path):
    """Given a path like 'backbone.layer1.0.conv3', return the path to the next bottleneck.
    Returns None if this is the last bottleneck."""
    parts = full_path.split('.')
    # parts: ['backbone', 'layer1', '0', 'conv3']
    layer_name = parts[1]  # e.g. 'layer1'
    idx = int(parts[2])
    layer = _get_module_by_path(torch.nn.Module(), '')  # placeholder
    # We can't easily walk here without the model, so return structured info
    return layer_name, idx


def apply_structural_pruning(model, layer_path, prune_ratio=0.5):
    """Apply structural pruning to a conv layer identified by module path (e.g. 'backbone.layer1.0.conv1')."""
    parts = layer_path.split('.')
    parent_path = '.'.join(parts[:-1])
    conv_name = parts[-1]

    try:
        parent = _get_module_by_path(model, parent_path)
    except AttributeError:
        print(f"  [警告] 路径 {layer_path} 不存在，跳过。")
        return model

    conv = getattr(parent, conv_name)
    if not isinstance(conv, nn.Conv2d):
        print(f"  [警告] {layer_path} 不是 Conv2d，跳过。")
        return model

    out_channels = conv.out_channels
    num_keep = max(1, int(out_channels * (1 - prune_ratio)))
    weight_norms = conv.weight.data.abs().sum(dim=(1, 2, 3))
    _, keep_indices = torch.topk(weight_norms, num_keep, sorted=True)
    keep_indices = keep_indices.sort()[0]

    new_conv = _prune_conv_output(conv, keep_indices)
    new_conv = new_conv.to(conv.weight.device)
    setattr(parent, conv_name, new_conv)

    if isinstance(parent, Bottleneck):
        _cascade_in_bottleneck(parent, conv_name, keep_indices)
        if conv_name == 'conv3':
            _cascade_to_next_bottleneck(model, layer_path, keep_indices)
    else:
        _cascade_in_flat_backbone(model, layer_path, keep_indices)

    return model


def _cascade_in_bottleneck(bn_module, pruned_conv_name, keep_indices):
    """Update subsequent BN and conv layers within the same Bottleneck."""
    if pruned_conv_name == 'conv1':
        bn_module.bn1 = _prune_bn(bn_module.bn1, keep_indices)
        bn_module.conv2 = _prune_conv_input(bn_module.conv2, keep_indices)
    elif pruned_conv_name == 'conv2':
        bn_module.bn2 = _prune_bn(bn_module.bn2, keep_indices)
        bn_module.conv3 = _prune_conv_input(bn_module.conv3, keep_indices)
    elif pruned_conv_name == 'conv3':
        bn_module.bn3 = _prune_bn(bn_module.bn3, keep_indices)
        if bn_module.downsample is not None:
            bn_module.downsample[0] = _prune_conv_output(bn_module.downsample[0], keep_indices)
            bn_module.downsample[1] = _prune_bn(bn_module.downsample[1], keep_indices)


def _cascade_to_next_bottleneck(model, pruned_path, keep_indices):
    """After pruning a bottleneck's conv3 output, update the next bottleneck's conv1 input."""
    parts = pruned_path.split('.')
    layer_name = parts[1]   # 'layer1'
    bn_idx = int(parts[2])  # 0

    backbone = model.backbone
    layer = getattr(backbone, layer_name)

    next_bn_idx = bn_idx + 1
    if next_bn_idx < len(layer):
        next_bn = layer[next_bn_idx]
        next_bn.conv1 = _prune_conv_input(next_bn.conv1, keep_indices)
        if next_bn.downsample is not None:
            next_bn.downsample[0] = _prune_conv_input(next_bn.downsample[0], keep_indices)
    else:
        layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
        cur_layer_idx = layer_names.index(layer_name)
        if cur_layer_idx < 3:
            next_layer = getattr(backbone, layer_names[cur_layer_idx + 1])
            if len(next_layer) > 0:
                first_bn = next_layer[0]
                first_bn.conv1 = _prune_conv_input(first_bn.conv1, keep_indices)
                if first_bn.downsample is not None:
                    first_bn.downsample[0] = _prune_conv_input(first_bn.downsample[0], keep_indices)
        else:
            head_conv = model.detection_head[0]
            new_head = nn.Conv2d(len(keep_indices), head_conv.out_channels,
                                 kernel_size=3, padding=1,
                                 bias=(head_conv.bias is not None))
            new_head.weight.data = head_conv.weight.data[:, keep_indices].clone()
            if head_conv.bias is not None:
                new_head.bias.data = head_conv.bias.data.clone()
            model.detection_head[0] = new_head


def _cascade_in_flat_backbone(model, pruned_path, keep_indices):
    """Fallback: flat Sequential cascade (VGG-style backbone compatibility)."""
    pass  # No longer needed for ResNet-50, kept as compatibility placeholder


def create_struct_pruned_model(base_weight_path, target_layers, prune_ratio=0.5):
    """Load pretrained weights, apply structural pruning, and save the full model."""
    print(f">>> [1/2] 正在生成结构化剪枝网络 | 目标层: {target_layers} | 比例: {prune_ratio}")

    model = LightWeightCarDetector(pretrained=False)
    model.load_state_dict(torch.load(base_weight_path, map_location='cpu'))

    for path in target_layers:
        print(f"  - 正在对 {path} 进行物理结构化剪枝...")
        model = apply_structural_pruning(model, layer_path=path, prune_ratio=prune_ratio)

    layers_str = "_".join(path.replace("backbone.", "").replace(".", "_") for path in target_layers)
    folder_name = f"layers_{layers_str}_ratio_{prune_ratio}"
    save_dir = os.path.join("model_archive", "struct_prunes", folder_name)
    os.makedirs(save_dir, exist_ok=True)

    save_path_pt = os.path.join(save_dir, "model_struct_pruned.pt")
    torch.save(model, save_path_pt)
    print(f"  - 物理剪枝模型已保存至: {save_path_pt}\n")

    return save_path_pt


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
                boxes.append([float(box.get('left')), float(box.get('top')),
                              float(box.get('left')) + float(box.get('width')),
                              float(box.get('top')) + float(box.get('height'))])
        all_gt_boxes[frame_id] = boxes
    return all_gt_boxes


def evaluate_on_test_set(test_images_root, test_xml_root, model_path, target_layers, prune_ratio,
                         iou_threshold=0.5, conf_threshold=0.3, result_txt="eval_results.txt"):
    print(f">>> [2/2] 开始评估物理剪枝模型: {model_path} ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()

    print("  - 正在计算真实 FLOPs 和 参数量...")
    dummy_input = torch.randn(1, 3, 416, 416).to(device)
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    flops_g = flops / 1e9
    params_m = params / 1e6

    transform = transforms.Compose([transforms.Resize((416, 416)), transforms.ToTensor()])
    all_stats = []
    total_gts = 0
    sequences = sorted(os.listdir(test_images_root))

    for seq in sequences:
        seq_path = os.path.join(test_images_root, seq)
        xml_path = os.path.join(test_xml_root, f"{seq}.xml")
        if not os.path.exists(xml_path):
            continue

        gt_data = parse_detrac_xml(xml_path)
        img_names = sorted([f for f in os.listdir(seq_path) if f.endswith(('.jpg', '.png'))])

        for i, img_name in enumerate(tqdm(img_names, desc=f"Seq: {seq}", leave=False)):
            frame_id = i + 1
            orig_img = Image.open(os.path.join(seq_path, img_name))
            w_orig, h_orig = orig_img.size
            img_tensor = transform(orig_img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor).float().squeeze(0).cpu()

            confidences = torch.sigmoid(output[..., 0])
            indices = (confidences > conf_threshold).nonzero()

            preds = []
            for idx in indices:
                gy, gx = idx[0], idx[1]
                cx = (gx + torch.sigmoid(output[gy, gx, 1])) * 32 * (w_orig / 416)
                cy = (gy + torch.sigmoid(output[gy, gx, 2])) * 32 * (h_orig / 416)
                pw = torch.sigmoid(output[gy, gx, 3]) * 416 * (w_orig / 416)
                ph = torch.sigmoid(output[gy, gx, 4]) * 416 * (h_orig / 416)
                preds.append([cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2,
                             confidences[gy, gx].item()])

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

                if best_iou >= iou_threshold:
                    all_stats.append((p[4], 1, 0))
                    matched_gts[match_idx] = True
                else:
                    all_stats.append((p[4], 0, 1))

    all_stats.sort(key=lambda x: x[0], reverse=True)
    tp_cum = np.cumsum([x[1] for x in all_stats])
    fp_cum = np.cumsum([x[2] for x in all_stats])
    ap = np.trapz(tp_cum / (tp_cum + fp_cum + 1e-6), tp_cum / (total_gts + 1e-6))

    with open(result_txt, "a", encoding="utf-8") as f:
        f.write(f"模型路径: {model_path}\n")
        f.write(f"剪枝层级: {target_layers} | 剪枝比例: {prune_ratio}\n")
        f.write(f"参数量: {params_m:.2f} M | 计算量: {flops_g:.2f} G\n")
        f.write(f"mAP@{int(iou_threshold * 100)}: {ap:.4f}\n")
        f.write("-" * 40 + "\n")

    print("-" * 30)
    print(f"评估完成！Layers: {target_layers} | Ratio: {prune_ratio}")
    print(f"Params: {params_m:.2f} M | FLOPs: {flops_g:.2f} G")
    print(f"mAP@{int(iou_threshold * 100)}: {ap:.4f}")
    print("-" * 30)


def evaluate_quick(model, test_images_root, test_xml_root, device, conf_threshold=0.05, max_sequences=10):
    """快速评估：只采样部分序列，返回 mAP 和推理速度"""
    import time
    import random
    model.eval()
    transform = transforms.Compose([transforms.Resize((416, 416)), transforms.ToTensor()])

    sequences = sorted(os.listdir(test_images_root))
    # 先过滤有 XML 标注的序列
    sequences = [s for s in sequences if os.path.exists(os.path.join(test_xml_root, f"{s}.xml"))]
    random.shuffle(sequences)
    sequences = sequences[:max_sequences]

    all_stats = []
    total_gts = 0
    total_time = 0
    total_imgs = 0

    for seq in sequences:
        seq_path = os.path.join(test_images_root, seq)
        xml_path = os.path.join(test_xml_root, f"{seq}.xml")
        if not os.path.exists(xml_path):
            continue
        gt_data = parse_detrac_xml(xml_path)
        img_names = sorted([f for f in os.listdir(seq_path) if f.endswith(('.jpg', '.png'))])

        for i, img_name in enumerate(img_names):
            frame_id = i + 1
            orig_img = Image.open(os.path.join(seq_path, img_name))
            w_orig, h_orig = orig_img.size
            img_tensor = transform(orig_img).unsqueeze(0).to(device)

            t_start = time.time()
            with torch.no_grad():
                output = model(img_tensor).float().squeeze(0).cpu()
            total_time += (time.time() - t_start) * 1000  # ms
            total_imgs += 1

            confidences = torch.sigmoid(output[..., 0])
            indices = (confidences > conf_threshold).nonzero()

            preds = []
            for idx_val in indices:
                gy, gx = idx_val[0], idx_val[1]
                cx = (gx + torch.sigmoid(output[gy, gx, 1])) * 32 * (w_orig / 416)
                cy = (gy + torch.sigmoid(output[gy, gx, 2])) * 32 * (h_orig / 416)
                pw = torch.sigmoid(output[gy, gx, 3]) * 416 * (w_orig / 416)
                ph = torch.sigmoid(output[gy, gx, 4]) * 416 * (h_orig / 416)
                preds.append([cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2,
                             confidences[gy, gx].item()])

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
                if best_iou >= 0.5:
                    all_stats.append((p[4], 1, 0))
                    matched_gts[match_idx] = True
                else:
                    all_stats.append((p[4], 0, 1))

    avg_speed = total_time / total_imgs if total_imgs > 0 else 0

    if all_stats:
        all_stats.sort(key=lambda x: x[0], reverse=True)
        tp_cum = np.cumsum([x[1] for x in all_stats])
        fp_cum = np.cumsum([x[2] for x in all_stats])
        ap = np.trapz(tp_cum / (tp_cum + fp_cum + 1e-6), tp_cum / (total_gts + 1e-6))
    else:
        ap = 0.0

    return ap, avg_speed


if __name__ == "__main__":
    import random
    random.seed(42)

    BASE_WEIGHTS = "train/epoch8/best.pth"
    OUT_DIR = "pruned_models"
    os.makedirs(OUT_DIR, exist_ok=True)

    TEST_IMAGES = "archive/DETRAC-Images/DETRAC-Images"
    TEST_XML = "archive/DETRAC-Test-Annotations-XML/DETRAC-Test-Annotations-XML"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==================== ResNet-50 层级定义 ====================
    # ResNet-50: layer1=3, layer2=4, layer3=6, layer4=3 bottlenecks
    # 残差网络约束：每层所有 conv3 必须一起剪枝（相同比例），否则 identity 不匹配
    LAYER4_CONV3S = [f"backbone.layer4.{i}.conv3" for i in range(3)]   # layer4: 3 bottlenecks
    LAYER3_CONV3S = [f"backbone.layer3.{i}.conv3" for i in range(6)]   # layer3: 6 bottlenecks
    LAYER2_CONV3S = [f"backbone.layer2.{i}.conv3" for i in range(4)]   # layer2: 4 bottlenecks

    # ==================== 10 个结构化剪枝实验 ====================
    EXPERIMENTS = [
        # ---- 单层剪枝 (layer4 only, 类比 M6-M10) ----
        {"name": "S1", "layers": LAYER4_CONV3S, "ratio": 0.3},
        {"name": "S2", "layers": LAYER4_CONV3S, "ratio": 0.4},
        {"name": "S3", "layers": LAYER4_CONV3S, "ratio": 0.5},
        {"name": "S4", "layers": LAYER4_CONV3S, "ratio": 0.6},
        {"name": "S5", "layers": LAYER4_CONV3S, "ratio": 0.7},
        # ---- 双层剪枝 (layer3+4, 类比 M1, M2, M4) ----
        {"name": "D1", "layers": LAYER3_CONV3S + LAYER4_CONV3S, "ratio": 0.3},
        {"name": "D2", "layers": LAYER3_CONV3S + LAYER4_CONV3S, "ratio": 0.4},
        {"name": "D3", "layers": LAYER3_CONV3S + LAYER4_CONV3S, "ratio": 0.5},
        # ---- 三层剪枝 (layer2+3+4, 类比 M3, M5) ----
        {"name": "T1", "layers": LAYER2_CONV3S + LAYER3_CONV3S + LAYER4_CONV3S, "ratio": 0.4},
        {"name": "T2", "layers": LAYER2_CONV3S + LAYER3_CONV3S + LAYER4_CONV3S, "ratio": 0.5},
    ]

    results = []

    for config in EXPERIMENTS:
        name = config["name"]
        curr_layers = config["layers"]
        curr_ratio = config["ratio"]

        print(f"\n{'=' * 60}")
        print(f"实验 {name} | Layers: {curr_layers} | Ratio: {curr_ratio}")
        print(f"{'=' * 60}")

        # Step 1: 创建剪枝模型
        print(f">>> [1/3] 创建结构化剪枝模型...")
        model = LightWeightCarDetector(pretrained=False)
        model.load_state_dict(torch.load(BASE_WEIGHTS, map_location='cpu'))

        for path in curr_layers:
            print(f"  - 剪枝 {path} (ratio={curr_ratio})")
            model = apply_structural_pruning(model, layer_path=path, prune_ratio=curr_ratio)

        # 参数量和 FLOPs
        dummy = torch.randn(1, 3, 416, 416)
        flops, params = profile(model, inputs=(dummy,), verbose=False)
        size_mb = os.path.getsize(BASE_WEIGHTS) / (1024 * 1024)  # approx

        # 保存权重 (state_dict 更安全)
        weights_name = f"{name}_layers_{'_'.join([p.split('.')[-2] + '.' + p.split('.')[-1] for p in curr_layers])}_ratio_{curr_ratio}.pth"
        weights_path = os.path.join(OUT_DIR, weights_name)
        torch.save(model.state_dict(), weights_path)
        actual_size_mb = os.path.getsize(weights_path) / (1024 * 1024)
        print(f"  - 已保存: {weights_path} ({actual_size_mb:.1f} MB)")

        # Step 2: 快速评估 mAP
        print(f">>> [2/3] 快速 mAP 评估 (采样 10 序列)...")
        model = model.to(device)
        mAP, speed_ms = evaluate_quick(model, TEST_IMAGES, TEST_XML, device, max_sequences=10)
        print(f"  - mAP: {mAP:.4f} | 推理速度: {speed_ms:.1f} ms/img")

        # Step 3: 如果 mAP 合理，跑完整 100 序列
        full_mAP = mAP
        if mAP > 0.05:
            print(f">>> [3/3] mAP 可用，跑完整 {len([s for s in sorted(os.listdir(TEST_IMAGES)) if os.path.exists(os.path.join(TEST_XML, f'{s}.xml'))])} 序列验证...")
            full_mAP, _ = evaluate_quick(model, TEST_IMAGES, TEST_XML, device, max_sequences=999)
            print(f"  - 完整 mAP: {full_mAP:.4f}")
        else:
            print(f">>> [3/3] mAP 过低 ({mAP:.4f})，跳过完整验证")

        results.append({
            "name": name,
            "layers": curr_layers,
            "ratio": curr_ratio,
            "params_m": params / 1e6,
            "flops_g": flops / 1e9,
            "size_mb": actual_size_mb,
            "mAP_full": full_mAP,
            "mAP_sample": mAP,
            "speed_ms": speed_ms,
            "weights": weights_path
        })

        print(f"  >> {name}: Params={params/1e6:.2f}M FLOPs={flops/1e9:.2f}G mAP={full_mAP:.4f} Speed={speed_ms:.1f}ms")

    # ==================== 结果汇总 ====================
    print(f"\n{'=' * 80}")
    print(f"实验完成！结果汇总")
    print(f"{'=' * 80}")
    print(f"{'Name':<6} {'Layers':<50} {'Ratio':<8} {'Params(M)':<10} {'FLOPs(G)':<10} {'Size(MB)':<10} {'mAP':<10} {'Speed(ms)':<10}")
    print("-" * 80)
    for r in results:
        layers_str = "+".join([p.split('.')[-2] + '.' + p.split('.')[-1] for p in r['layers']])
        print(f"{r['name']:<6} {layers_str:<50} {r['ratio']:<8.1%} {r['params_m']:<10.2f} {r['flops_g']:<10.2f} {r['size_mb']:<10.1f} {r['mAP_full']:<10.4f} {r['speed_ms']:<10.1f}")

    # 保存结果到文件
    with open(os.path.join(OUT_DIR, "results.txt"), "w") as f:
        f.write(f"{'Name':<6} {'Layers':<50} {'Ratio':<8} {'Params(M)':<10} {'FLOPs(G)':<10} {'Size(MB)':<10} {'mAP':<10} {'Speed(ms)':<10}\n")
        f.write("-" * 80 + "\n")
        for r in results:
            layers_str = "+".join([p.split('.')[-2] + '.' + p.split('.')[-1] for p in r['layers']])
            f.write(f"{r['name']:<6} {layers_str:<50} {r['ratio']:<8.1%} {r['params_m']:<10.2f} {r['flops_g']:<10.2f} {r['size_mb']:<10.1f} {r['mAP_full']:<10.4f} {r['speed_ms']:<10.1f}\n")

    print(f"\n所有权重已保存到: {OUT_DIR}/")
    print(f"结果文件: {OUT_DIR}/results.txt")
