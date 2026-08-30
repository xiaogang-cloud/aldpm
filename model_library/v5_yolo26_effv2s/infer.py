#!/usr/bin/env python3
"""infer entry for V5 (yolo26_effv2s)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from model_library.runtime import infer_main

if __name__ == "__main__":
    infer_main(Path(__file__).resolve().parent)
