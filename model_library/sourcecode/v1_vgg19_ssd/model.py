"""V1: VGG-19 backbone with the unchanged shared classic SSD head."""
from model_library.vision_models.classic_ssd import ClassicSSDDetector, build_from_config

MODEL_ID = "vgg19_ssd"

def build_model(config, *, initialize_backbone=False):
    if config.get("model_id") != MODEL_ID:
        raise ValueError("configuration does not belong to V1")
    return build_from_config(config, initialize_backbone=initialize_backbone)
