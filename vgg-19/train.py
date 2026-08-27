import os
import torch
import torch.optim as optim
import numpy as np
import xml.etree.ElementTree as ET
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms

from utils.dataset import DetracDataset
from utils.loss import YoloSimpleLoss
from detector import LightWeightCarDetector
from utils.scheduler import get_cosine_schedule_with_warmup

# ==================== 验证所需辅助函数 ====================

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

def evaluate(model, test_images_root, test_xml_root, device, iou_threshold=0.5, conf_threshold=0.3, max_sequences=10):
    """内存级模型评估，直接计算并返回当前 mAP，默认只采样 10 个序列加速验证"""
    model.eval()  # 确保进入评估模式
    transform = transforms.Compose([transforms.Resize((416, 416)), transforms.ToTensor()])
    
    all_stats = [] # 存储 (confidence, tp, fp)
    total_gts = 0
    sequences = sorted(os.listdir(test_images_root))
    import random; random.shuffle(sequences)
    sequences = sequences[:max_sequences]

    # 为了避免在 epoch 进度条中刷屏，验证过程的 tqdm 设置为 leave=False
    seq_pbar = tqdm(sequences, desc="Validating on Test Set", leave=False)

    for seq in seq_pbar:
        seq_path = os.path.join(test_images_root, seq)
        xml_path = os.path.join(test_xml_root, f"{seq}.xml")
        if not os.path.exists(xml_path): continue
        
        gt_data = parse_detrac_xml(xml_path)
        img_names = sorted([f for f in os.listdir(seq_path) if f.endswith(('.jpg', '.png'))])

        for i, img_name in enumerate(img_names):
            frame_id = i + 1 
            img_path = os.path.join(seq_path, img_name)
            
            orig_img = Image.open(img_path)
            w_orig, h_orig = orig_img.size
            img_tensor = transform(orig_img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(img_tensor).float().squeeze(0).cpu()
            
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

            preds = sorted(preds, key=lambda x: x[4], reverse=True)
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
                
                if best_iou >= iou_threshold:
                    all_stats.append((p[4], 1, 0)) # TP
                    matched_gts[match_idx] = True
                else:
                    all_stats.append((p[4], 0, 1)) # FP

    if len(all_stats) == 0:
        return 0.0

    all_stats.sort(key=lambda x: x[0], reverse=True)
    tp_cum = np.cumsum([x[1] for x in all_stats])
    fp_cum = np.cumsum([x[2] for x in all_stats])
    recalls = tp_cum / (total_gts + 1e-6)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-6)
    
    ap = np.trapz(precisions, recalls) 
    return ap

# ==================== 训练主逻辑 ====================

def train():
    # 配置参数
    BATCH_SIZE = 40
    LEARNING_RATE = 1e-5
    EPOCHS = 10
    ETA_MIN = 1e-7
    PRETRAINED_PATH = "car_detector_epoch10.pth"  
    SAVE_DIR = "train" 
    
    # 验证集路径配置
    TEST_IMAGES_ROOT = r"archive/DETRAC-Images/DETRAC-Images"
    TEST_XML_ROOT = r"archive/DETRAC-Test-Annotations-XML/DETRAC-Test-Annotations-XML"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 准备数据
    train_dataset = DetracDataset(
        images_dir="archive/DETRAC-Images/DETRAC-Images", 
        annotations_dir="archive/DETRAC-Train-Annotations-XML/DETRAC-Train-Annotations-XML"
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    # 2. 准备模型
    model = LightWeightCarDetector(pretrained=False).to(device)
    
    if PRETRAINED_PATH and os.path.exists(PRETRAINED_PATH):
        print(f"Loading weights from {PRETRAINED_PATH} for fine-tuning...")
        # 启用 weights_only=False，以兼容可能的模型物理结构变更（如结构化剪枝后的模型加载）
        state_dict = torch.load(PRETRAINED_PATH, map_location=device, weights_only=False)
        # 如果是完整的模型对象而不是 state_dict，这里可能需要调整，假设此时保存的是 state_dict
        model.load_state_dict(state_dict)
    else:
        print("No pretrained weights found, training from scratch.")

    criterion = YoloSimpleLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = get_cosine_schedule_with_warmup(optimizer, epochs=EPOCHS, eta_min=ETA_MIN)

    # 3. 训练循环初始化，使用 mAP 作为最优模型评判标准
    best_map50 = 0.0  

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        current_lr = optimizer.param_groups[0]['lr']
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}] LR: {current_lr:.6f}")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images, targets = images.to(device), targets.to(device)

            predictions = model(images)
            loss = criterion(predictions, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # 更新学习率并计算训练集平均 loss
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        
        # 4. 执行 Epoch 级别的全面验证
        print(f"\n--> Epoch [{epoch+1}/{EPOCHS}] Training Completed | Average Loss: {avg_loss:.4f}")
        print("Starting evaluation on test set...")
        
        # 进行验证并获取当前 epoch 的 mAP
        current_map50 = evaluate(
            model=model, 
            test_images_root=TEST_IMAGES_ROOT, 
            test_xml_root=TEST_XML_ROOT, 
            device=device,
            iou_threshold=0.5
        )
        print(f"Epoch [{epoch+1}/{EPOCHS}] mAP@50: {current_map50:.4f}")

        # 5. 文件夹管理与最优模型保存
        epoch_dir = os.path.join(SAVE_DIR, f"epoch{epoch+1}")
        os.makedirs(epoch_dir, exist_ok=True)

        # 无论表现如何，始终保存当前 epoch 的 latest 权重
        current_save_path = os.path.join(epoch_dir, "latest.pth")
        torch.save(model.state_dict(), current_save_path)

        # 根据 mAP 决定是否保存 best 权重
        if current_map50 > best_map50:
            print(f"*** New best mAP@50 found! ({best_map50:.4f} --> {current_map50:.4f}) ***")
            best_map50 = current_map50
            best_save_path = os.path.join(epoch_dir, "best.pth")
            torch.save(model.state_dict(), best_save_path)
        print("-" * 50)

    # 最终训练结束，保存兜底模型
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "car_detector_final.pth"))
    print(f"Training Complete! Best overall mAP@50: {best_map50:.4f}. All results saved in '{SAVE_DIR}/' folder.")

if __name__ == "__main__":
    train()