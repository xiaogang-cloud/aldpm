"""Path-independent integrity for fixed val annotations; not image-byte hashing."""
import hashlib
import json
from pathlib import Path


def manifest_summary(path):
    digest = hashlib.sha256()
    images = boxes = 0
    seen = set()
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            identity = (row["sequence"], row["file_name"])
            if identity in seen:
                raise ValueError("Duplicate sequence/frame identity")
            seen.add(identity)
            image = Path(row["image_path"])
            if image.name != row["file_name"] or image.parent.name != row["sequence"]:
                raise ValueError("Image path differs from sequence/frame identity")
            # Only absolute host paths are ignored; row order, all annotations,
            # ignored regions, sequence, filename and dimensions remain hashed.
            canonical = {k: v for k, v in row.items() if k not in ("image_path", "label_path")}
            digest.update((json.dumps(canonical, sort_keys=True, separators=(",", ":")) + "\n").encode())
            images += 1
            boxes += len(row["boxes"])
    return dict(semantic_sha256=digest.hexdigest(), images=images, ground_truth_boxes=boxes)
