import torch.optim.lr_scheduler as lr_scheduler

def get_cosine_schedule_with_warmup(optimizer, epochs, eta_min=1e-6):
    """
    创建一个余弦退火调度器。
    Args:
        optimizer: 优化器
        epochs: 总训练轮数 (T_max)
        eta_min: 最小学习率，默认为 1e-6
    """
    # T_max 通常设置为总训练 epochs
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    return scheduler