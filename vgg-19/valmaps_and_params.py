import os
import torch
import torch.nn as nn
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms
from thop import profile

# 导入你的模型定义
from detector import LightWeightCarDetector

# =============================================================
# 工具函数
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
                boxes.append([float(box.get('left')), float(box.get('top')), 
                              float(box.get('left')) + float(box.get('width')), 
                              float(box.get('top')) + float(box.get('height'))])
        all_gt_boxes[frame_id] = boxes
    return all_gt_boxes

# =============================================================
# 核心评估类
# =============================================================
class ModelEvaluator:
    def __init__(self, img_root, xml_root, device=None):
        self.img_root = img_root
        self.xml_root = xml_root
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([transforms.Resize((416, 416)), transforms.ToTensor()])

    def load_model(self, model_path):
        """支持加载 .pt 完整对象或 .pth 权重"""
        print(f"\n[正在加载] {model_path}")
        
        # 尝试通过扩展名或内容加载
        try:
            # 这里的逻辑：先尝试作为 state_dict 加载，如果失败则作为完整模型加载
            checkpoint = torch.load(model_path, map_location='cpu')
            
            if isinstance(checkpoint, nn.Module):
                model = checkpoint
                print("--- 检测到完整模型对象 (.pt) ---")
            else:
                model = LightWeightCarDetector(pretrained=False)
                model.load_state_dict(checkpoint)
                print("--- 检测到权重字典 (.pth) ---")
            
            return model.to(self.device).eval()
        except Exception as e:
            print(f"加载失败: {e}")
            return None

    def get_complexity(self, model):
        """计算 FLOPs 和 参数量"""
        dummy_input = torch.randn(1, 3, 416, 416).to(self.device)
        flops, params = profile(model, inputs=(dummy_input, ), verbose=False)
        return flops / 1e9, params / 1e6

    def run_eval(self, model_path, iou_threshold=0.5, conf_threshold=0.3):
        model = self.load_model(model_path)
        if model is None: return

        # 1. 统计复杂度
        gflops, mparams = self.get_complexity(model)

        # 2. 运行推理评估
        all_stats = [] 
        total_gts = 0
        sequences = sorted([s for s in os.listdir(self.img_root) if os.path.isdir(os.path.join(self.img_root, s))])

        for seq in tqdm(sequences, desc="评估序列进度"):
            seq_path = os.path.join(self.img_root, seq)
            xml_path = os.path.join(self.xml_root, f"{seq}.xml")
            if not os.path.exists(xml_path): continue
            
            gt_data = parse_detrac_xml(xml_path)
            img_names = sorted([f for f in os.listdir(seq_path) if f.endswith(('.jpg', '.png'))])

            for i, img_name in enumerate(img_names):
                frame_id = i + 1 
                orig_img = Image.open(os.path.join(seq_path, img_name))
                w_orig, h_orig = orig_img.size
                img_tensor = self.transform(orig_img).unsqueeze(0).to(self.device)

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
                    preds.append([cx - pw/2, cy - ph/2, cx + pw/2, cy + ph/2, confidences[gy, gx].item()])

                preds = sorted(preds, key=lambda x: x[4], reverse=True)
                gts = gt_data.get(frame_id, [])
                total_gts += len(gts)
                
                matched_gts = [False] * len(gts)
                for p in preds:
                    best_iou, match_idx = 0, -1
                    for g_idx, g in enumerate(gts):
                        if matched_gts[g_idx]: continue
                        iou = box_iou(p[:4], g)
                        if iou > best_iou: best_iou, match_idx = iou, g_idx
                    
                    if best_iou >= iou_threshold:
                        all_stats.append((p[4], 1, 0)) 
                        matched_gts[match_idx] = True
                    else:
                        all_stats.append((p[4], 0, 1)) 

        # 3. 计算 AP
        all_stats.sort(key=lambda x: x[0], reverse=True)
        tp_cum = np.cumsum([x[1] for x in all_stats])
        fp_cum = np.cumsum([x[2] for x in all_stats])
        mAP50 = np.trapz(tp_cum / (tp_cum + fp_cum + 1e-6), tp_cum / (total_gts + 1e-6)) 

        # 4. 打印最终结果
        print("\n" + "="*40)
        print(f"评估模型: {os.path.basename(model_path)}")
        print(f"参数量 (Params): {mparams:.3f} MB")
        print(f"计算量 (FLOPs):  {gflops:.3f} GFLOPS")
        print(f"准确率 (mAP@50): {mAP50:.4f}")
        print("="*40 + "\n")

# =============================================================
# 使用示例
# =============================================================
if __name__ == "__main__":
    # 配置路径
    TEST_IMG = r"archive\DETRAC-Images\DETRAC-Images"
    TEST_XML = r"archive\DETRAC-Test-Annotations-XML\DETRAC-Test-Annotations-XML"
    
    evaluator = ModelEvaluator(TEST_IMG, TEST_XML)

    # 你可以放一个列表，批量测试不同的模型
    MODELS_TO_TEST = [
        "car_detector_epoch10.pth", # 原始权重
        # 剪枝后的模型
    ]

    for m_path in MODELS_TO_TEST:
        if os.path.exists(m_path):
            evaluator.run_eval(m_path)
        else:
            print(f"文件不存在: {m_path}")