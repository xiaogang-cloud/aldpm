#!/usr/bin/env python3
"""Download the locked vision weights from domestic mirrors and verify SHA256."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "model_library/pretrained_weights/pretrained_weights.lock.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "model_library/pretrained_weights")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for record in lock["files"]:
        destination = args.output_dir / record["filename"]
        expected_hash = record["sha256"]
        expected_size = int(record["bytes"])
        if destination.is_file() and destination.stat().st_size == expected_size:
            if sha256(destination) == expected_hash:
                print(f"verified {destination}")
                continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(record["mirror_url"], headers={"User-Agent": "aldpm-weights/1"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
        if temporary.stat().st_size != expected_size or sha256(temporary) != expected_hash:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"integrity check failed for {record['filename']}")
        temporary.replace(destination)
        print(f"downloaded and verified {destination}")


if __name__ == "__main__":
    main()
