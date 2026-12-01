# nature's image: metalog-jax with JAX on CUDA 12, zarr, numcodecs, rocksdict and this
# package. .github/workflows/image.yml builds it on GitHub and pushes it to
# ghcr.io/<owner>/nature; runs pin it by digest. Build it from the repository root:
#
#   docker build --platform linux/amd64 --build-arg GIT_SHA="$(git rev-parse HEAD)" \
#     --build-arg VERSION=0.1.0 -t nature .
#
# The CUDA libraries come from the jax[cuda12] wheels that uv.lock pins (through
# metalog-jax's gpu extra), so no CUDA base image is needed: the host provides only
# the driver.

# uv and Python, pinned by version and digest: the same pins as metalog-jax's GPU
# benchmark image
FROM ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b AS uv
FROM python:3.13.15-slim-bookworm@sha256:2325bb286ec344af3e5898cc224b5844e2707ac6e26b1632516fd3edc84a5e26

ARG GIT_SHA=unknown
ARG VERSION=unknown
ARG UV_LOCK_SHA256=unknown

LABEL org.opencontainers.image.description="nature: a metalog fit to every location-month of real datasets, at scale" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${VERSION}" \
      io.github.tjefferies.nature.uv-lock-sha256="${UV_LOCK_SHA256}"

# JAX_PLATFORMS keeps the CPU too, so the merge pod (which has no GPU) can set
# JAX_PLATFORMS=cpu. With preallocation off, the worker records its own peak memory.
# The compilation cache moves to the fits volume at run time, so pods share it.
# UV_NO_CACHE keeps uv's download cache out of the layers: with it, the dependency
# layer held every CUDA wheel twice (about 7 GB compressed) and filled the runner's disk.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    JAX_PLATFORMS=cuda,cpu \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    BENCH_DATA=/data \
    BENCH_FITS=/fits \
    BENCH_RESULTS=/results \
    BENCH_SCRATCH=/tmp/nature-sst

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/nature

# The locked dependencies first, so that a source change reuses this layer
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra gpu --no-install-project

# The import check runs on the CPU: the builder has no GPU driver, and with CUDA
# requested, the CUDA plugin's version check fails there and logs a traceback.
COPY nature ./nature
RUN uv sync --frozen --no-dev --extra gpu --no-editable \
    && python -c "import json, os; json.dump({'git_sha': os.environ['GIT_SHA'], 'version': os.environ['VERSION'], 'uv_lock_sha256': os.environ['UV_LOCK_SHA256'], 'image': 'nature'}, open('/opt/nature/build-info.json', 'w'), indent=1)" \
    && JAX_PLATFORMS=cpu python -c "import zarr, numcodecs, rocksdict, metalog_jax, nature.run.worker"

# Run as an unprivileged user; /results is writable by any user, so that docker run
# --user can write results to a mounted directory
RUN useradd --create-home --uid 1000 bench && mkdir -m 1777 /results
USER 1000

ENTRYPOINT ["python", "-m", "nature"]
