"""HTTPS requests, S3 listings and resumable streaming downloads."""

import hashlib
import html
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import CHUNK, USER_AGENT, WRITE_BUFFER
from .retrying import DOWNLOAD, PROBE, IncompleteDownload, RetryError


def _open(url: str, headers: dict | None = None, method: str = "GET", timeout=90):
    """Open an HTTPS URL as USER_AGENT; nothing else is ever opened."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing to open {url!r}")
    request = urllib.request.Request(
        url, method=method, headers={"User-Agent": USER_AGENT, **(headers or {})}
    )
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310


@DOWNLOAD
def read_url(url: str, headers: dict | None = None, timeout=120) -> bytes:
    """GET a URL's whole body."""
    with _open(url, headers, timeout=timeout) as response:
        body = response.read()
        length = response.headers.get("Content-Length")
    if length and int(length) != len(body):
        raise IncompleteDownload(f"{len(body)} of {length} bytes")
    return body


@PROBE
def _head_size(url: str) -> int | None:
    with _open(url, method="HEAD", timeout=60) as response:
        length = response.headers.get("Content-Length")
        return int(length) if length else None


@PROBE
def _ranged_size(url: str) -> int | None:
    with _open(url, {"Range": "bytes=0-0"}, timeout=120) as response:
        total = (response.headers.get("Content-Range") or "").rpartition("/")[2]
        return int(total) if total.isdigit() else None


def remote_size(url: str) -> int | None:
    """A URL's size: HEAD, or a one-byte ranged GET where HEAD fails; None if absent.

    Raises:
        RuntimeError: If neither gives a size.
    """
    for probe in (_head_size, _ranged_size):
        try:
            size = probe(url)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            continue
        except RetryError:
            continue
        if size:
            return size
    raise RuntimeError(f"{url}: couldn't read its size")


def _tag(text: str, name: str) -> str | None:
    match = re.search(f"<{name}>(.*?)</{name}>", text, re.S)
    return html.unescape(match.group(1)) if match else None


def s3_list(bucket: str, prefix: str, delimiter: str | None = None) -> list[dict]:
    """Every object under a prefix of a public bucket, by anonymous ListObjectsV2."""
    objects, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        url = f"https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(query)}"
        text = read_url(url).decode()
        for block in re.findall(r"<Contents>(.*?)</Contents>", text, re.S):
            objects.append(
                {
                    "key": _tag(block, "Key"),
                    "bytes": int(_tag(block, "Size")),
                    "etag": (_tag(block, "ETag") or "").strip('"'),
                    "last_modified": _tag(block, "LastModified"),
                }
            )
        if _tag(text, "IsTruncated") != "true":
            return objects
        token = _tag(text, "NextContinuationToken")


def _single_part_md5(etag: str) -> str | None:
    """An S3 ETag is the object's MD5 unless the object was uploaded in parts."""
    return etag if re.fullmatch(r"[0-9a-f]{32}", etag or "") else None


@DOWNLOAD
def stream_to(url: str, part: Path, headers: dict | None, memo: dict, on_bytes=None) -> tuple:
    """Stream url into part, resuming the bytes an earlier attempt left.

    A retry asks for the rest with a Range request, validated by If-Range with the
    first response's ETag or Last-Modified, which ``memo`` carries between
    attempts: if the file changed meanwhile, the server sends it whole, and the
    download starts over. The length is checked, and an S3 object's MD5 against
    its response's ETag (the response's, not the listing's, because NOAA rewrites
    GHCN-Daily's files daily).

    ``on_bytes`` is called with each chunk's size as it arrives, for progress.

    Returns:
        tuple: The bytes, the SHA-256, and the ETag and Last-Modified.
    """
    have = part.stat().st_size if memo.get("validator") and part.exists() else 0
    request = dict(headers or {})
    if have:
        request |= {"Range": f"bytes={have}-", "If-Range": memo["validator"]}
    sha256, md5 = hashlib.sha256(), hashlib.md5()  # noqa: S324
    with _open(url, request, timeout=300) as response:
        content_range = response.headers.get("Content-Range") or ""
        resumed = bool(have) and response.status == 206 and content_range.startswith(f"bytes {have}-")
        if resumed:
            total = content_range.rpartition("/")[2]
            with open(part, "rb") as earlier:
                while chunk := earlier.read(CHUNK):
                    sha256.update(chunk)
                    md5.update(chunk)
        else:
            have, total = 0, response.headers.get("Content-Length")
            etag = response.headers.get("ETag")
            memo["meta"] = {
                "etag": (etag or "").strip('"') or None,
                "last_modified": response.headers.get("Last-Modified"),
            }
            # If-Range needs a strong ETag or a date
            strong = etag if etag and not etag.startswith("W/") else None
            memo["validator"] = strong or memo["meta"]["last_modified"]
        count = have
        with open(part, "ab" if resumed else "wb", buffering=WRITE_BUFFER) as out:
            while chunk := response.read(CHUNK):
                sha256.update(chunk)
                md5.update(chunk)
                out.write(chunk)
                count += len(chunk)
                if on_bytes:
                    on_bytes(len(chunk))
    if total and total.isdigit() and int(total) != count:
        raise IncompleteDownload(f"{count} of {total} bytes")
    meta = memo["meta"]
    expected = _single_part_md5(meta["etag"]) if ".s3.amazonaws.com/" in url else None
    if expected and md5.hexdigest() != expected:
        memo.pop("validator", None)  # the next attempt starts over
        raise IncompleteDownload("MD5 doesn't match the ETag")
    return count, sha256.hexdigest(), meta

