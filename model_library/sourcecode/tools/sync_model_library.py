#!/usr/bin/env python3
"""Materialize verified original artifacts from download staging into model_library.

No SSH, training, deletion of source artifacts, or checkpoint reserialization.
Existing mismatches stop the run. Hard links preserve bytes without duplicating
large checkpoints; use a byte-for-byte copy across filesystems.
"""
import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.runtime import sha256, resolve


def valid(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def sync(check_only=False):
    results = []
    manifests = sorted((ROOT / "model_library/runtime/models").glob("v*/manifest.json"))
    candidates = {}
    for manifest in manifests:
        for entry in json.loads(manifest.read_text())["files"]:
            candidates.setdefault(entry["sha256"], []).extend([resolve(entry["source"]), manifest.parent / entry["path"]])
    for manifest in manifests:
        data = json.loads(manifest.read_text())
        row = dict(id=data["id"], complete=True, files=[])
        for entry in data["files"]:
            dest, source = manifest.parent / entry["path"], resolve(entry["source"])
            if not source.is_file():
                # Reuse only byte-identical evidence, when another verified copy exists.
                source = next((p for p in candidates[entry["sha256"]] if valid(p, entry)), source)
            if dest.exists() and not valid(dest, entry):
                raise RuntimeError(f"Existing artifact mismatch; preserved: {dest}")
            if not dest.exists() and not check_only and valid(source, entry):
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    with source.open("rb") as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                if not valid(dest, entry):
                    raise RuntimeError(f"Artifact changed during sync: {dest}")
            ok = valid(dest, entry)
            row["complete"] &= ok
            row["files"].append(dict(path=entry["path"], verified=ok))
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows = sync(args.check_only)
    print(json.dumps(dict(models=rows, all_files_verified=len(rows) == 5 and all(r["complete"] for r in rows)), indent=2))
    return 0 if len(rows) == 5 and all(r["complete"] for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
