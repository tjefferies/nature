"""Copying a store: checked file by file, resumable, refusing a changed source."""

import pytest

from data.copying import run_local
from data.reader import open_store
from data.tests.test_epa import transform


def test_a_copy_is_identical_resumes_and_repairs(volumes, tmp_path):
    transform(volumes)
    staging, out = volumes[1], tmp_path / "transformed"
    (report,) = run_local(staging, out, ["epa"]).values()
    assert report["copied_bytes"] == report["bytes"] > 0
    assert open_store(out / "zarr" / "epa.zarr").attrs["complete"] is True
    assert run_local(staging, out, ["epa"])["epa"] == {"dataset": "epa", "skipped": True}
    # A damaged file on the transformed volume is copied again
    damaged = next(p for p in (out / "zarr" / "epa.zarr").rglob("c/*") if p.is_file())
    damaged.write_bytes(b"not a chunk")
    (out / "manifest" / "epa.zarr.json").unlink()
    (report,) = run_local(staging, out, ["epa"]).values()
    assert 0 < report["copied_bytes"] < report["bytes"]
    assert damaged.read_bytes() == (staging / "zarr" / "epa.zarr" / damaged.relative_to(out / "zarr" / "epa.zarr")).read_bytes()


def test_a_changed_staging_store_is_refused(volumes, tmp_path):
    from data.retrying import RetryError

    transform(volumes)
    staging = volumes[1]
    chunk = next(p for p in (staging / "zarr" / "epa.zarr").rglob("c/*") if p.is_file())
    chunk.write_bytes(chunk.read_bytes() + b"x")
    with pytest.raises(RetryError, match="SHA-256|read back"):
        run_local(staging, tmp_path / "transformed", ["epa"])
