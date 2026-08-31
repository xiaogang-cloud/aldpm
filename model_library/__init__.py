"""Stable checkpoint module names; implementation lives in sourcecode/."""
from pathlib import Path

# PyTorch pickles refer to model_library.vision_models and the original family
# packages. Search the relocated source first without reserializing weights.
__path__.insert(0, str(Path(__file__).resolve().parent / "sourcecode"))
