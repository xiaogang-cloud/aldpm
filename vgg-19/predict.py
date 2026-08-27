import os
import torch
import cv2
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from detector import LightWeightCarDetector

def predict_folder_to_video(input_images_dir, model_path, output_video_path, fps=25.0, conf_threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. 核心加载逻辑 ---
    if model_path.endswith(".pt"):
        # 针对结构化剪枝后的完整对象 (包含了修改后的物理结构)
        print(f">>> 检测到结构化剪枝模型 (.pt)，正在直接加载物理结构与权重...")
        model = torch.load(model_path, map_location=device, weights_only=False)
    else:
        # 针对普通 .pth 权重
        model = LightWeightCarDetector(pretrained=False)
        is_quant = "quant" in model_path.lower()
        
        if is_quant:
            print(">>> 检测到量化权重标识，正在转换浅层 FP16 结构...")
            if hasattr(model.backbone, 'conv1') and isinstance(model.backbone.conv1, torch.nn.Conv2d):
                model.backbone.conv1.half()
            else:
                for name, module in model.backbone.named_children():
                    if int(name) < 10 and isinstance(module, torch.nn.Conv2d):
                        module.half()
        
        print(f">>> 正在加载权重字典: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    
    model.to(device).eval()

    # --- 2. 准备工作 ---
    transform = transforms.Compose([
        transforms.Resize((416, 416)), 
        transforms.ToTensor()
    ])
    
    img_names = sorted([f for f in os.listdir(input_images_dir) if f.lower().endswith(('.jpg', '.png'))])
    if not img_names:
        print("错误: 输入目录中没有图片！")
        return

    # 获取原图尺寸用于视频写入
    sample_img = cv2.imread(os.path.join(input_images_dir, img_names[0]))
    h_orig, w_orig = sample_img.shape[:2]
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w_orig, h_orig))

    print(f"开始处理，共 {len(img_names)} 帧...")

    # --- 3. 循环推理 ---
    for i, name in enumerate(img_names):
        frame = cv2.imread(os.path.join(input_images_dir, name))
        # 预处理
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(device)
        
        # 检查是否为混合精度模型 (FP16)
        is_fp16 = next(model.parameters()).dtype == torch.float16
        if is_fp16:
            img_tensor = img_tensor.half()

        with torch.no_grad():
            output = model(img_tensor) # shape: [1, 13, 13, 5]

        # --- 4. 解码与绘图 (已更新为矩形框) ---
        output = output.float().squeeze(0).cpu() # [13, 13, 5]
        confidences = torch.sigmoid(output[..., 0]) # 置信度
        
        # 找到超过阈值的网格索引
        mask = confidences > conf_threshold
        indices = mask.nonzero()
        
        # 缩放比例
        scale_x = w_orig / 416
        scale_y = h_orig / 416
        
        for idx in indices:
            gy, gx = idx[0], idx[1] 
            conf = confidences[gy, gx].item()
            
            # --- YOLO 解码逻辑 ---
            # 1. 中心点坐标 (相对于 416x416)
            cx_416 = (gx + torch.sigmoid(output[gy, gx, 1])) * 32
            cy_416 = (gy + torch.sigmoid(output[gy, gx, 2])) * 32
            
            # 2. 预测宽高 (这里假设输出第4,5位是经过sigmoid的宽高比例)
            w_416 = torch.sigmoid(output[gy, gx, 3]) * 416
            h_416 = torch.sigmoid(output[gy, gx, 4]) * 416

            # 3. 转换回原图坐标
            real_cx = cx_416 * scale_x
            real_cy = cy_416 * scale_y
            real_w  = w_416 * scale_x
            real_h  = h_416 * scale_y

            # 4. 计算左上角和右下角用于画框
            x1 = int(real_cx - real_w / 2)
            y1 = int(real_cy - real_h / 2)
            x2 = int(real_cx + real_w / 2)
            y2 = int(real_cy + real_h / 2)

            # --- 开始画图 ---
            # 画矩形框 (颜色为绿色 BGR: 0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 在框上方画一个实心小矩形作为文字背景，防止文字看不清
            label = f"Car: {conf:.2f}"
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            # 确保文字背景框不会超出图像上边界
            bg_y1 = max(0, y1 - t_size[1] - 4)
            cv2.rectangle(frame, (x1, bg_y1), (x1 + t_size[0], y1), (0, 255, 0), -1)
            
            # 写字 (黑色)
            cv2.putText(frame, label, (x1, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        
        out.write(frame)
        if (i + 1) % 50 == 0:
            print(f" 进度: [{i+1}/{len(img_names)}]")

    out.release()
    print(f"\n>>> 推理完成！视频已保存至: {output_video_path}")

# =============================================================
# 主程序入口
# =============================================================
if __name__ == "__main__":
    # 1. 设定路径 (根据你的实际情况修改)
    # 场景 A: 测试量化模型
    # TEST_MODEL = "model_1_quant.pth"
    
    # 场景 B: 测试结构化剪枝后的物理模型
    # TEST_MODEL = "model_struct_pruned.pt" 
    
    # 场景 C: 测试原始模型
    TEST_MODEL = "car_detector_epoch10.pth"

    # 加上了 r 防止 windows 路径转义报错
    INPUT_DIR = r"archive\DETRAC-Images\DETRAC-Images\MVI_40892"  
    OUTPUT_VIDEO = "result_predict.mp4" # 输出视频名

    # 检查路径是否存在
    if not os.path.exists(INPUT_DIR):
        print(f"错误: 找不到输入目录 {INPUT_DIR}")
    else:
        predict_folder_to_video(
            input_images_dir=INPUT_DIR,
            model_path=TEST_MODEL,
            output_video_path=OUTPUT_VIDEO,
            fps=25.0,
            conf_threshold=0.4 # 科研演示建议阈值调高一点，画面更干净
        )