"""V2: ResNet-50 backbone with the unchanged shared classic SSD head."""
from model_library.vision_models.classic_ssd import ClassicSSDDetector, build_from_config

MODEL_ID = "resnet50_ssd"

def build_model(config, *, initialize_backbone=False):
    if config.get("model_id") != MODEL_ID:
        raise ValueError("configuration does not belong to V2")
    return build_from_config(config, initialize_backbone=initialize_backbone)
