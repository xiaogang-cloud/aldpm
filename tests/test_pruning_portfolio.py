"""Safety checks for the independently copied, immutable baseline inputs."""
import json
from pathlib import Path

import pytest

from model_library.tools.prepare_pruning_portfolio import independent_copy, sha256, write_once


def test_copy_preserves_original_and_is_independent(tmp_path):
    source, target = tmp_path / "original.pt", tmp_path / "models/copy.pt"
    source.write_bytes(b"trusted checkpoint")
    expected = sha256(source)
    independent_copy(source, target, expected)
    assert source.stat().st_ino != target.stat().st_ino
    independent_copy(source, target, expected)
    target.write_bytes(b"student checkpoint")
    assert sha256(source) == expected
    with pytest.raises(ValueError, match="refusing overwrite"):
        independent_copy(source, target, expected)


def test_bad_source_does_not_create_checkpoint(tmp_path):
    source, target = tmp_path / "original.pt", tmp_path / "copy.pt"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source SHA"):
        independent_copy(source, target, "0" * 64)
    assert not target.exists()


def test_reject_link_to_original(tmp_path):
    source, target = tmp_path / "original.pt", tmp_path / "copy.pt"
    source.write_bytes(b"checkpoint")
    target.symlink_to(source)
    with pytest.raises(ValueError, match="symlinks"):
        independent_copy(source, target, sha256(source))
    target.unlink()
    import os
    os.link(source, target)
    with pytest.raises(ValueError, match="inode"):
        independent_copy(source, target, sha256(source))


def test_metadata_refuses_overwrite(tmp_path):
    path = tmp_path / "metadata.json"
    write_once(path, {"status": "planned"})
    write_once(path, {"status": "planned"})
    with pytest.raises(ValueError, match="refusing overwrite"):
        write_once(path, {"status": "ready"})
    assert json.loads(path.read_text()) == {"status": "planned"}
