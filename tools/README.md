# 临时下载监控入口

视觉实现均已收进`model_library/`。这里只保留两段短转发入口：

- `archive_vision_delivery_20260830.py`：兼容正在运行的原权重下载任务。
- `sync_model_library.py`：兼容现有定时交付监控。

实际代码在`model_library/tools/`，新命令直接使用该目录。下载全部结束并确认监控退出后，才可移除此桥接目录。这里没有第二套模型、训练器或评测器。
