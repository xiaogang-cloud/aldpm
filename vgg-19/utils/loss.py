import torch
import torch.nn as nn

class YoloSimpleLoss(nn.Module):
    def __init__(self):
        super(YoloSimpleLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()
        self.sigmoid = nn.Sigmoid()

    def forward(self, predictions, target):
        # predictions shape: [Batch, 13, 13, 5]
        
        # 将网络输出转为实际的预测含义
        pred_conf = self.sigmoid(predictions[..., 0])       # [B, 13, 13]
        pred_boxes = self.sigmoid(predictions[..., 1:3])    # [B, 13, 13, 2] 中心点偏移
        pred_wh = torch.exp(predictions[..., 3:5])          # [B, 13, 13, 2] 宽高指数化防负数
        
        target_conf = target[..., 0]                        # [B, 13, 13]
        target_boxes = target[..., 1:3]
        target_wh = target[..., 3:5]

        # 1. 只有真实有物体的网格才计算坐标误差 (obj_mask)
        obj_mask = target_conf == 1
        
        box_loss = self.mse(pred_boxes[obj_mask], target_boxes[obj_mask])
        wh_loss = self.mse(pred_wh[obj_mask], target_wh[obj_mask])
        
        # 2. 置信度误差 (所有网格都要算)
        conf_loss = self.bce(pred_conf, target_conf)

        # 加权求和 (通常坐标位置更重要，权重给大一点)
        total_loss = conf_loss + 5.0 * box_loss + 5.0 * wh_loss
        return total_loss