#!/usr/bin/env python3
"""Read-only verification of all five initialization weights; no downloads."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.runtime import sha256


def verify():
    library = ROOT / "model_library"
    lock_path = library / "pretrained_weights/pretrained_weights.lock.json"
    if sha256(lock_path) != "06b0cd06e68133ded7d23102ea7d313401b9bc68c92694911ae89791e3fa4615":
        raise ValueError("Original pretrained lock file changed")
    files = json.loads(lock_path.read_text())["files"]
    for item in files:
        path = library / "pretrained_weights" / item["filename"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Missing/incomplete/modified pretrained weights: {path}")
        print(f"PASS {item['filename']} {item['bytes']} bytes {item['sha256']}")
    aliases = list((library / "runtime/models").glob("v*/weights/pretrained.json"))
    if len(aliases) != 5:
        raise ValueError("Expected five model-to-pretrained mappings")
    for metadata in aliases:
        item = json.loads(metadata.read_text())
        canonical = (library / "pretrained_weights" / item["filename"]).resolve()
        alias = metadata.parent / item["local_alias"]
        if not alias.is_file() or alias.resolve() != canonical:
            raise ValueError(f"Pretrained alias missing or incorrect: {alias}")
    return len(files)


if __name__ == "__main__":
    print(f"Verified {verify()} initialization weights and their five aliases.")
