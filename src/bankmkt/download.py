"""Download a file once and refuse it if its contents ever change."""

import hashlib
import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


class DataError(ValueError):
    """The input does not match what the analysis expects."""


def fetch(url: str, path: Path, sha256: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s", path.name)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise DataError(f"{path} has checksum {digest}, expected {sha256}. Delete it and retry.")
    return path
