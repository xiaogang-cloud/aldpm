#!/usr/bin/env python3
"""Temporary entry bridge for the existing artifact monitor; no model code here."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_library.tools.sync_model_library import main

if __name__ == "__main__":
    raise SystemExit(main())
