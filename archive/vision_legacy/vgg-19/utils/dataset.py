import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import xml.etree.ElementTree as ET

class DetracDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, grid_size=13, img_size=(416, 416)):
        """
        Args:
            images_dir (str): DETRAC-Images 的路径 (例如 'archive/DETRAC-Images')
            annotations_dir (str): XML 标注文件夹的路径 (例如 'archive/DETRAC-Train-Annotations-XML')
            grid_size (int): YOLO 划分的网格数量，默认 13
            img_size (tuple): 模型期望的输入尺寸，默认 (416, 416)
        """
        self.images_dir = images_dir
        self.grid_size = grid_size
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
        ])
        
        # 核心：用于存储所有有效样本的列表
        # 格式: [{'img_path': '...', 'boxes': [[left, top, width, height], ...]}, ...]
        self.samples = []
        
        print("正在解析 XML 标注文件，这可能需要几十秒钟...")
        self._parse_annotations(annotations_dir)
        print(f"解析完成！共加载了 {len(self.samples)} 张有标注的图片。")

    def _parse_annotations(self, annotations_dir):
        # 遍历所有的 XML 文件
        for xml_file in os.listdir(annotations_dir):
            if not xml_file.endswith('.xml'):
                continue
                
            xml_path = os.path.join(annotations_dir, xml_file)
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # sequence name 就是图片对应的子文件夹名，例如 'MVI_39031'
            seq_name = root.attrib.get('name')
            seq_img_dir = os.path.join(self.images_dir, seq_name)
            
            # 如果图片文件夹不存在，跳过
            if not os.path.isdir(seq_img_dir):
                continue
            
            # 遍历该序列下的每一帧
            for frame in root.findall('frame'):
                frame_num = int(frame.attrib['num'])
                # DETRAC 的图片通常命名为 img00001.jpg, img00002.jpg
                img_name = f"img{frame_num:05d}.jpg" 
                img_path = os.path.join(seq_img_dir, img_name)
                
                boxes = []
                target_list = frame.find('target_list')
                if target_list is not None:
                    for target in target_list.findall('target'):
                        # 获取车辆类型属性 (如果你只想识别小汽车 car，可以解开下面的注释进行过滤)
                        # attr = target.find('attribute')
                        # if attr is not None and attr.attrib.get('vehicle_type') != 'car':
                        #     continue
                        
                        box_elem = target.find('box')
                        if box_elem is not None:
                            # 提取绝对像素坐标
                            left = float(box_elem.attrib['left'])
                            top = float(box_elem.attrib['top'])
                            width = float(box_elem.attrib['width'])
                            height = float(box_elem.attrib['height'])
                            boxes.append([left, top, width, height])
                
                # 即使某一帧没有车 (boxes为空)，我们也把它加进数据集作为负样本(背景)，这对降低误报率有好处
                # 但需要确保图片文件确实存在于硬盘上
                if os.path.exists(img_path):
                    self.samples.append({
                        'img_path': img_path,
                        'boxes': boxes
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 1. 读取并处理图片
        image = Image.open(sample['img_path']).convert("RGB")
        orig_w, orig_h = image.size  # 保存原始尺寸，用于后续将坐标归一化
        image = self.transform(image)

        # 2. 构建目标张量 target tensor: [13, 13, 5]
        target = torch.zeros((self.grid_size, self.grid_size, 5))
        
        for box in sample['boxes']:
            left, top, width, height = box
            
            # 计算中心点坐标
            cx_absolute = left + width / 2.0
            cy_absolute = top + height / 2.0
            
            # 归一化到 0~1 之间 (相对于原图尺寸)
            cx = cx_absolute / orig_w
            cy = cy_absolute / orig_h
            w = width / orig_w
            h = height / orig_h
            
            # 越界保护 (有时候标注框会轻微超出图片边界)
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            
            # 确定中心点落在哪一个网格 (0 ~ grid_size-1)
            grid_x = int(cx * self.grid_size)
            grid_y = int(cy * self.grid_size)
            
            # 防止索引越界 (比如 cx 刚好等于 1.0 时)
            grid_x = min(grid_x, self.grid_size - 1)
            grid_y = min(grid_y, self.grid_size - 1)
            
            # 计算相对于网格左上角的偏移量 (0~1)
            offset_x = cx * self.grid_size - grid_x
            offset_y = cy * self.grid_size - grid_y
            
            # 填充 target: 如果同一个网格出现两个车，YOLOv1/这里的设计是直接覆盖（保留最后一个）
            target[grid_y, grid_x, 0] = 1.0  # 置信度：有车
            target[grid_y, grid_x, 1:5] = torch.tensor([offset_x, offset_y, w, h])

        return image, target

# # --- 测试代码 ---
# if __name__ == '__main__':
#     # 假设你的终端运行在与 archive 文件夹同级的目录下
#     img_dir = "archive/DETRAC-Images"
#     xml_dir = "archive/DETRAC-Train-Annotations-XML"
    
#     # 简单的测试，确保不报错
#     try:
#         dataset = DetracDataset(images_dir=img_dir, annotations_dir=xml_dir)
#         img, target = dataset[0]
#         print(f"成功读取第一条数据！")
#         print(f"图片 Tensor 形状: {img.shape}")
#         print(f"标签 Tensor 形状: {target.shape}")
#         print(f"该图片中有 {int(target[..., 0].sum().item())} 个网格包含了车辆。")
#     except Exception as e:
#         print(f"测试失败，请检查路径是否正确。错误信息: {e}")