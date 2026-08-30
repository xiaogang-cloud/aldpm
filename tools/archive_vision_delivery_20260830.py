#!/usr/bin/env python3
"""Temporary entry bridge for the already-running download and its monitor."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_library.tools.archive_vision_delivery_20260830 import main

if __name__ == "__main__":
    main()
