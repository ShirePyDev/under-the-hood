"""Download a public file once and check its SHA-256 before anything uses it."""

import hashlib
import ssl
import urllib.request
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ssl_context():
    # Some Python builds ship without certificates; certifi comes with transformers.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, path: Path, expected_sha256: str) -> Path:
    """Download url to path unless it is already there, then check the SHA-256."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, context=_ssl_context()) as response:
            path.write_bytes(response.read())
    digest = sha256(path)
    if digest != expected_sha256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {expected_sha256}. Delete it and run again.")
    return path
