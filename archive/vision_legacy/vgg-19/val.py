"""Legacy approximate evaluator.

Do not use this module for formal experiment tables. Use
``tools/evaluate_simplegrid_coco.py`` and the shared pycocotools COCOeval path.
"""

import os
import torch
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms

def box_iou(box1, box2):
    """计算两个矩形框的 IoU"""
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    iou = inter_area / (area1 + area2 - inter_area + 1e-6)
    return iou

def parse_detrac_xml(xml_path):
    """解析 DETRAC XML 标注文件"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    all_gt_boxes = {}
    for frame in root.findall('frame'):
        frame_id = int(frame.get('num'))
        boxes = []
        target_list = frame.find('target_list')
        if target_list is not None:
            for target in target_list.findall('target'):
                box = target.find('box')
                left = float(box.get('left'))
                top = float(box.get('top'))
                width = float(box.get('width'))
                height = float(box.get('height'))
                boxes.append([left, top, left + width, top + height])
        all_gt_boxes[frame_id] = boxes
    return all_gt_boxes

def decode_predictions(output, w_orig, h_orig, conf_threshold=0.3):
    """解码 FX 模型输出为 bbox"""
    output = output.cpu()
    confidences = torch.sigmoid(output[..., 0])
    mask = confidences > conf_threshold
    indices = mask.nonzero()
    preds = []

    for idx in indices:
        gy, gx = idx[0], idx[1]
        conf = confidences[gy, gx].item()
        cx = (gx + torch.sigmoid(output[gy, gx, 1])) * 32 * (w_orig / 416)
        cy = (gy + torch.sigmoid(output[gy, gx, 2])) * 32 * (h_orig / 416)
        pw = torch.sigmoid(output[gy, gx, 3]) * 416 * (w_orig / 416)
        ph = torch.sigmoid(output[gy, gx, 4]) * 416 * (h_orig / 416)
        preds.append([cx - pw/2, cy - ph/2, cx + pw/2, cy + ph/2, conf])
    return sorted(preds, key=lambda x: x[4], reverse=True)

def evaluate_on_test_set(test_images_root, test_xml_root, model_path, iou_threshold=0.5, conf_threshold=0.3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"正在加载 FX 量化模型: {model_path}")
    # 直接加载完整 GraphModule（确保来源可信）
    model = torch.load(model_path, map_location=device)
    model.eval()
    model.to(device)

    transform = transforms.Compose([transforms.Resize((416, 416)), transforms.ToTensor()])

    all_stats = []
    total_gts = 0

    sequences = sorted(os.listdir(test_images_root))
    print(f"正在评估 {len(sequences)} 个测试序列...")

    for seq in sequences:
        seq_path = os.path.join(test_images_root, seq)
        xml_path = os.path.join(test_xml_root, f"{seq}.xml")
        if not os.path.exists(xml_path):
            continue

        gt_data = parse_detrac_xml(xml_path)
        img_names = sorted([f for f in os.listdir(seq_path) if f.endswith(('.jpg', '.png'))])

        for i, img_name in enumerate(tqdm(img_names, desc=f"Seq: {seq}", leave=False)):
            frame_id = i + 1
            img_path = os.path.join(seq_path, img_name)

            orig_img = Image.open(img_path).convert('RGB')
            w_orig, h_orig = orig_img.size
            img_tensor = transform(orig_img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor).float().squeeze(0)  # [13,13,5] 假设输出

            preds = decode_predictions(output, w_orig, h_orig, conf_threshold)
            gts = gt_data.get(frame_id, [])
            total_gts += len(gts)

            matched_gts = [False] * len(gts)
            for p in preds:
                best_iou = 0
                match_idx = -1
                for g_idx, g in enumerate(gts):
                    if matched_gts[g_idx]:
                        continue
                    iou = box_iou(p[:4], g)
                    if iou > best_iou:
                        best_iou = iou
                        match_idx = g_idx
                if best_iou >= iou_threshold:
                    all_stats.append((p[4], 1, 0))
                    matched_gts[match_idx] = True
                else:
                    all_stats.append((p[4], 0, 1))

    all_stats.sort(key=lambda x: x[0], reverse=True)
    tp_cum = np.cumsum([x[1] for x in all_stats])
    fp_cum = np.cumsum([x[2] for x in all_stats])
    recalls = tp_cum / (total_gts + 1e-6)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-6)
    ap = np.trapz(precisions, recalls)

    print("-" * 30)
    print("评估完成！")
    print(f"Total GT Boxes: {total_gts}")
    print(f"mAP@{int(iou_threshold*100)}: {ap:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    import sys
    from detector import LightWeightCarDetector

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = sys.argv[1] if len(sys.argv) > 1 else "train/epoch8/best.pth"

    print(f"Loading model from: {model_path}")
    model = LightWeightCarDetector(pretrained=False).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()

    test_images_root = "archive/DETRAC-Images/DETRAC-Images"
    test_xml_root = "archive/DETRAC-Test-Annotations-XML/DETRAC-Test-Annotations-XML"

    transform = transforms.Compose([transforms.Resize((416, 416)), transforms.ToTensor()])

    all_stats = []
    total_gts = 0
    sequences = sorted(os.listdir(test_images_root))
    print(f"Evaluating all {len(sequences)} test sequences...")

    for seq in tqdm(sequences, desc="Sequences"):
        seq_path = os.path.join(test_images_root, seq)
        xml_path = os.path.join(test_xml_root, f"{seq}.xml")
        if not os.path.exists(xml_path):
            continue
        gt_data = parse_detrac_xml(xml_path)
        img_names = sorted([f for f in os.listdir(seq_path) if f.endswith(('.jpg', '.png'))])

        for i, img_name in enumerate(img_names):
            frame_id = i + 1
            img_path = os.path.join(seq_path, img_name)
            orig_img = Image.open(img_path).convert('RGB')
            w_orig, h_orig = orig_img.size
            img_tensor = transform(orig_img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor).float().squeeze(0)

            preds = decode_predictions(output, w_orig, h_orig, conf_threshold=0.3)
            gts = gt_data.get(frame_id, [])
            total_gts += len(gts)

            matched_gts = [False] * len(gts)
            for p in preds:
                best_iou = 0
                match_idx = -1
                for g_idx, g in enumerate(gts):
                    if matched_gts[g_idx]: continue
                    iou = box_iou(p[:4], g)
                    if iou > best_iou:
                        best_iou = iou
                        match_idx = g_idx
                if best_iou >= 0.5:
                    all_stats.append((p[4], 1, 0))
                    matched_gts[match_idx] = True
                else:
                    all_stats.append((p[4], 0, 1))

    if all_stats:
        all_stats.sort(key=lambda x: x[0], reverse=True)
        tp_cum = np.cumsum([x[1] for x in all_stats])
        fp_cum = np.cumsum([x[2] for x in all_stats])
        recalls = tp_cum / (total_gts + 1e-6)
        precisions = tp_cum / (tp_cum + fp_cum + 1e-6)
        ap = np.trapz(precisions, recalls)
        print(f"\n{'='*40}")
        print(f"Total GT Boxes: {total_gts}")
        print(f"mAP@50: {ap:.4f}")
        print(f"{'='*40}")
    else:
        print("No predictions found!")
