#!/usr/bin/env python3
"""train entry for V3 (yolo26_native)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from model_library.runtime import train_main

if __name__ == "__main__":
    train_main(ROOT / "model_library/runtime/models/v3_yolo26_native")
