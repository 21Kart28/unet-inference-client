"""One scan on the MONAI Label server, with failures sorted into temporary and permanent."""

from __future__ import annotations

import gzip
import zlib
from urllib.parse import quote

import requests

from gpu_queue import config


class TemporaryError(Exception):
    """Worth trying again later."""


class PermanentError(Exception):
    """Trying again would fail the same way."""


def idle_models() -> list[str] | None:
    """The models the server has, or None when it is down or busy.

    MONAI Label runs a scan on its event loop, so /info/ gets no answer until the scan ends. That
    covers what the database cannot see: a scan still running for a worker that has died.
    """
    try:
        response = requests.get(f"{config.GPU_SERVER}/info/", timeout=config.IDLE_TIMEOUT)
        response.raise_for_status()
        return list(response.json().get("models", {}))
    except (requests.RequestException, ValueError):
        return None


def run_scan(case_id: str, model: str) -> tuple[bytes, str]:
    """Run one scan and return the image and its file extension.

    Error messages leave out str(exc). It holds the URL, and a case ID can be a patient ID.
    """
    try:
        # The server answers 500 for an unknown case, which would look like a temporary failure.
        found = requests.head(f"{config.GPU_SERVER}/datastore/image", params={"image": case_id}, timeout=30)
        if found.status_code == 404:
            raise PermanentError("The GPU server has no scan with that case ID. Check the spelling.")
        response = requests.post(
            f"{config.GPU_SERVER}/infer/{quote(model, safe='')}",
            params={"image": case_id, "output": "image"},
            timeout=(5, config.SCAN_TIMEOUT),
        )
    except requests.ReadTimeout:
        # Not retried: it already had the shared GPU for the whole time limit.
        raise PermanentError(f"The scan was still running after {config.SCAN_TIMEOUT / 60:g} minutes.") from None
    except requests.RequestException:
        raise TemporaryError("The connection to the GPU server failed.") from None

    status = response.status_code
    if status >= 500 or status in (408, 429):
        raise TemporaryError(f"The GPU server reported an error (HTTP {status}).")
    if status != 200:
        raise PermanentError(f"The GPU server refused the scan (HTTP {status}).")
    return check_image(response.content)


def check_image(payload: bytes) -> tuple[bytes, str]:
    if payload[:2] == b"\x1f\x8b":
        try:
            payload = gzip.decompress(payload)
        except (OSError, EOFError, zlib.error):
            raise PermanentError("The GPU server sent a damaged file.") from None
    if payload[:4] == b"NRRD":
        return payload, "nrrd"
    # A NIfTI file starts with its header size, 348, in either byte order.
    if payload[:4] in (b"\x5c\x01\x00\x00", b"\x00\x00\x01\x5c"):
        return payload, "nii"
    raise PermanentError("The GPU server sent something that is not an NRRD or NIfTI image.")
