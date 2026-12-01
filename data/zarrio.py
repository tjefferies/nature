"""Writing zarr v3 stores: arrays with one set of codecs, provenance, and a summary written last.

A store is complete only when its root's ``complete`` attribute is set and its
summary, manifest/<dataset>.zarr.json, exists: the summary lists every file in
the store with its size and SHA-256, so a copy can be checked file by file. A
partial store with the same inputs and transform version is resumed, variable by
variable; anything else is deleted and written again.
"""

import concurrent.futures
import hashlib
import importlib.metadata
import os
import platform
import shutil
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec

from .layout import Input, Layout, inputs_digest, sha256_file
from .logs import _duration, _gb, log, utc_now
from .volume import read_json, write_json

# Bumped whenever a transform's output changes, so that older stores are redone
TRANSFORM_VERSION = 1
# zstd, with the shuffle that suits the values, measured on gridMET 2024:
# bitshuffle for smooth fields such as temperature (2.39x, against 1.99x with byte
# shuffle), byte shuffle for sparse ones such as precipitation (5.22x, against 4.15x)
SMOOTH = BloscCodec(cname="zstd", clevel=9, shuffle="bitshuffle")
SPARSE = BloscCodec(cname="zstd", clevel=9, shuffle="shuffle")
COMPRESSOR = SPARSE
LIBRARIES = ("zarr", "numcodecs", "numpy", "h5py", "polars")
# 1-D tables are chunked by this many entries
TABLE_CHUNK = 1 << 20
HASH_WORKERS = 8


def _versions() -> dict:
    found = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return found


def package_digest() -> str:
    """A SHA-256 of this package's Python sources, which made the store."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def provenance(dataset: str, manifest: dict, files: list[Input], **described) -> dict:
    """What a store came from and how: for its root attributes and its summary."""
    return {
        "dataset": dataset,
        "title": manifest.get("title"),
        "source": manifest.get("source"),
        "citation": manifest.get("citation"),
        "terms": manifest.get("terms"),
        "inputs_digest": inputs_digest(files),
        "inputs": {"files": len(files), "bytes": sum(f.bytes for f in files)},
        "transform": {
            "version": TRANSFORM_VERSION,
            "package_digest": package_digest(),
            "libraries": _versions(),
        },
        "created": utc_now(),
        **described,
    }


def summary_is_current(layout: Layout, dataset: str, digest: str) -> bool:
    """Whether the dataset's store is complete, from these inputs, by this version."""
    path = layout.summary(dataset)
    if not path.is_file():
        return False
    summary = read_json(path)
    prov = summary.get("provenance", {})
    return (
        summary.get("complete") is True
        and prov.get("inputs_digest") == digest
        and prov.get("transform", {}).get("version") == TRANSFORM_VERSION
    )


def open_store(layout: Layout, dataset: str, attributes: dict) -> tuple[zarr.Group, bool]:
    """The dataset's store, resumed if it's partial with the same inputs, else new.

    Returns:
        tuple: The root group, and whether it was resumed.
    """
    path = layout.store(dataset)
    if path.exists():
        try:
            root = zarr.open_group(zarr.storage.LocalStore(path), mode="r+")
            old = dict(root.attrs)
            same = (
                old.get("inputs_digest") == attributes["inputs_digest"]
                and old.get("transform", {}).get("version") == TRANSFORM_VERSION
                and not old.get("complete")
            )
        except (OSError, ValueError, KeyError, zarr.errors.ZarrError):
            same = False
        if same:
            log.info("%s: resuming the partial store at %s", dataset, path)
            return root, True
        log.info("%s: removing the store at %s, from other inputs or an older version", dataset, path)
        shutil.rmtree(path)
    layout.summary(dataset).unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(zarr.storage.LocalStore(path), mode="w", zarr_format=3, attributes=attributes)
    return root, False


def create_array(group: zarr.Group, name: str, shape, chunks, dtype, fill_value, dims, attributes=None,
                 compressor=COMPRESSOR):
    """An array with named dimensions and zstd compression; a chunk that's all fill
    isn't written."""
    return group.create_array(
        name,
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        fill_value=fill_value,
        compressors=compressor,
        dimension_names=dims,
        attributes=attributes or {},
        overwrite=True,
    )


def write_table(group: zarr.Group, name: str, columns: dict[str, np.ndarray], dim: str, attributes=None) -> None:
    """1-D arrays that share a dimension, such as location/latitude and location/longitude."""
    for key, values in columns.items():
        values = np.asarray(values)
        is_text = values.dtype.kind in "UOS"
        dtype = str if is_text else values.dtype
        fill = "" if is_text else (np.nan if values.dtype.kind == "f" else 0)
        array = create_array(
            group,
            f"{name}/{key}",
            shape=values.shape,
            chunks=(max(1, min(len(values), TABLE_CHUNK)),),
            dtype=dtype,
            fill_value=fill,
            dims=(dim,),
            attributes=(attributes or {}).get(key),
        )
        if len(values):
            array[:] = values.astype(str) if is_text else values


def _describe_arrays(group: zarr.Group, prefix: str = "") -> dict:
    found = {}
    for name, array in group.arrays():
        meta = array.metadata
        found[f"{prefix}{name}"] = {
            "shape": list(array.shape),
            "chunks": list(array.chunks),
            "dtype": str(array.dtype),
            "fill_value": meta.fill_value.item() if hasattr(meta.fill_value, "item") else meta.fill_value,
            "dimension_names": list(meta.dimension_names or []),
            "attributes": dict(array.attrs),
        }
    for name, sub in group.groups():
        found |= _describe_arrays(sub, f"{prefix}{name}/")
    return found


def finish_store(layout: Layout, dataset: str, extra: dict | None = None) -> dict:
    """Mark the store complete, then write its summary: every file with its SHA-256.

    The summary is written last, so that a store with a summary is whole.
    """
    import time

    began = time.monotonic()
    path = layout.store(dataset)
    root = zarr.open_group(zarr.storage.LocalStore(path), mode="r+")
    root.attrs.update({"complete": True, "completed": utc_now(), **(extra or {})})
    rels = sorted(
        os.path.relpath(os.path.join(d, f), path) for d, _, names in os.walk(path) for f in names
    )
    with concurrent.futures.ThreadPoolExecutor(HASH_WORKERS) as pool:
        hashes = list(pool.map(lambda rel: sha256_file(path / rel), rels))
    files = [
        {"path": rel, "bytes": (path / rel).stat().st_size, "sha256": h}
        for rel, h in zip(rels, hashes, strict=True)
    ]
    attrs = dict(root.attrs)
    summary = {
        "dataset": dataset,
        "store": f"zarr/{dataset}.zarr",
        "complete": True,
        "bytes": sum(f["bytes"] for f in files),
        "files": files,
        "arrays": _describe_arrays(root),
        "provenance": {k: attrs[k] for k in attrs if k != "complete"},
    }
    write_json(layout.summary(dataset), summary)
    log.info(
        "%s: store complete: %s files, %s GB; summary written in %s",
        dataset,
        f"{len(files):,}",
        _gb(summary["bytes"]),
        _duration(time.monotonic() - began),
    )
    return summary
