"""nature's data: download the datasets to a Runpod volume, then transform them to zarr.

Run it from the repository root as ``uv run --project data -m data``. The
downloads and the pod plumbing use only the standard library; the transforms need
the ``transform`` dependency group, and reading the zarr needs the ``reader`` group.
"""
