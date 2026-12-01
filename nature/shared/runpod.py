"""A minimal client for Runpod's REST API v2, and helpers for pods' served results.

Copied from metalog-jax's GPU benchmark (nature/shared/runpod.py), which has the
same author and license, so that this repository stands alone. Standard library only.
"""

import json
import os
import re
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from nature.shared.common import open_url

API = "https://api.runpod.io/v2"
REPO_DIR = Path(__file__).resolve().parents[2]
PORT = 8000
_RETRIES = 5
# The tag GHCR gives an image's attestation: sha256-<the image's digest>
_ATTESTATION_TAG = re.compile(r":sha256-([0-9a-f]{64})$")


class RunpodError(RuntimeError):
    """A Runpod API request failed."""

    def __init__(self, status: int, detail: str):
        """Keep the HTTP status and the response's detail."""
        super().__init__(f"Runpod API returned {status}: {detail}")
        self.status = status


class RunpodClient:
    """A minimal client for Runpod's REST API v2."""

    def __init__(self, api_key: str, base: str = API, timeout: float = 30.0):
        """Authenticate every request with the API key."""
        self.api_key, self.base, self.timeout = api_key, base.rstrip("/"), timeout

    def request(self, method: str, path: str, body=None, query: dict | None = None):
        """Send a request, retrying rate limits and server errors.

        Args:
            method: The HTTP method.
            path: The path under the API's base, such as ``/pods``.
            body: A JSON body, or None.
            query: Query parameters, or None.

        Returns:
            The decoded JSON response, or None for an empty one.

        Raises:
            RunpodError: For a client error, or a server error after the retries.
        """
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode(query, doseq=True)
        data = None if body is None else json.dumps(body).encode()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(_RETRIES):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with open_url(req, timeout=self.timeout) as response:
                    text = response.read().decode()
                    return json.loads(text) if text.strip() else None
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:500]
                if error.code == 429 or error.code >= 500:
                    if attempt + 1 < _RETRIES:
                        wait = float(error.headers.get("Retry-After") or 2**attempt)
                        time.sleep(min(wait, 60))
                        continue
                raise RunpodError(error.code, detail) from None
        raise RunpodError(0, "no response")  # pragma: no cover

    def gpu_catalog(self, cloud: str, min_cuda: str | None) -> list[dict]:
        """GPU types with prices and availability for pods on a cloud."""
        query = {"include": "AVAILABILITY", "product": "POD", "cloud": cloud}
        if min_cuda:
            query["minCudaVersion"] = min_cuda
        return self.request("GET", "/catalog/gpus", query=query)["gpus"]

    def create_pod(self, body: dict) -> dict:
        """Create a pod."""
        return self.request("POST", "/pods", body=body)

    def get_pod(self, pod_id: str) -> dict:
        """A pod's current record."""
        return self.request("GET", f"/pods/{pod_id}")

    def delete_pod(self, pod_id: str) -> bool:
        """Terminate a pod; True if it was there."""
        try:
            self.request("DELETE", f"/pods/{pod_id}")
        except RunpodError as error:
            if error.status == 404:
                return False
            raise
        return True

    def list_pods(self) -> list[dict]:
        """Every pod on the account."""
        response = self.request("GET", "/pods")
        if isinstance(response, dict):
            return response.get("pods") or response.get("data") or []
        return response or []

    def pod_billing(self, pod_id: str, start: str, end: str) -> dict:
        """A pod's charges by the hour from ``start`` to ``end`` (RFC 3339)."""
        query = {
            "podId": pod_id,
            "startTime": start,
            "endTime": end,
            "bucketSize": "hour",
        }
        return self.request("GET", "/billing/pods", query=query)


def cuda_runtime(lock: Path = REPO_DIR / "uv.lock") -> str:
    """The CUDA runtime that uv.lock pins, as ``major.minor``: the hosts' minimum."""
    packages = tomllib.loads(lock.read_text())["package"]
    version = next(
        p["version"] for p in packages if p["name"] == "nvidia-cuda-runtime-cu12"
    )
    return ".".join(version.split(".")[:2])


def proxy_url(pod_id: str) -> str:
    """The Runpod proxy's URL for a pod's results port."""
    return f"https://{pod_id}-{PORT}.proxy.runpod.net"


def fetch(url: str, timeout: float = 90.0) -> bytes:
    """GET a URL without credentials (the proxy is public; the token is the path)."""
    with open_url(url, timeout=timeout) as response:
        return response.read()


def check_image(image: str) -> None:
    """Runs use an image digest, never a tag, so that every run is reproducible.

    GHCR also lists a ``sha256-<digest>`` tag beside the image: the image's
    provenance attestation, named after the image's digest. The error for it gives
    the image's reference.

    Raises:
        ValueError: If the image isn't pinned by digest.
    """
    if "@sha256:" in image:
        return
    attestation = _ATTESTATION_TAG.search(image)
    if attestation:
        fixed = f"{image[: attestation.start()]}@sha256:{attestation.group(1)}"
        raise ValueError(
            f"{image!r} is the image's provenance attestation, not the image; "
            f"pass {fixed}"
        )
    raise ValueError(f"pass the image by digest (…@sha256:…), not {image!r}")


def _client() -> RunpodClient:
    """A client with the key from RUNPOD_API_KEY.

    Raises:
        SystemExit: If RUNPOD_API_KEY isn't set.
    """
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("set RUNPOD_API_KEY to a Runpod API key")
    return RunpodClient(key)
