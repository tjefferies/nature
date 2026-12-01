"""Shared helpers: synthetic raw volumes, laid out as the fetch leaves them."""

import hashlib
import json
from pathlib import Path

import pytest


def write_raw(root: Path, dataset: str, files: dict[str, bytes], **manifest) -> Path:
    """Write files under root/raw/ and a complete manifest/<dataset>.json for them."""
    records = {}
    for rel, data in files.items():
        path = root / "raw" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        records[rel] = {"url": f"https://example.invalid/{rel}", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (root / "manifest").mkdir(parents=True, exist_ok=True)
    (root / "manifest" / f"{dataset}.json").write_text(json.dumps({
        "dataset": dataset, "title": f"{dataset} (synthetic)", "source": "tests", "citation": "tests",
        "terms": "tests", "files": records, "complete": True, **manifest,
    }))
    return root


@pytest.fixture
def volumes(tmp_path):
    """A raw volume's directory and a staging volume's directory."""
    raw, out = tmp_path / "raw-volume", tmp_path / "staging-volume"
    raw.mkdir()
    out.mkdir()
    return raw, out
