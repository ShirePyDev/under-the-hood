"""Tests for download.py. A local file stands in for the remote one.

Run from the repository root:

    uv run pytest lab
"""

import hashlib

import pytest

from lab.download import fetch, sha256


def test_fetch_downloads_once_and_checks_the_checksum(tmp_path):
    source = tmp_path / "remote.txt"
    source.write_bytes(b"benchmark rows\n")
    digest = hashlib.sha256(b"benchmark rows\n").hexdigest()
    target = tmp_path / "data" / "local.txt"

    assert fetch(source.as_uri(), target, digest) == target
    assert target.read_bytes() == b"benchmark rows\n"
    assert sha256(target) == digest

    source.unlink()  # a second call must not download again
    assert fetch(source.as_uri(), target, digest) == target


def test_fetch_rejects_a_file_with_another_checksum(tmp_path):
    source = tmp_path / "remote.txt"
    source.write_bytes(b"changed rows\n")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(source.as_uri(), tmp_path / "local.txt", "0" * 64)
