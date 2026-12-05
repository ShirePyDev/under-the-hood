"""Download Tiny Shakespeare (1.1 MB of plain text) and check that it is the expected file.

Run from the repository root:

    uv run python 01_build_gpt/prepare.py

The text goes to 01_build_gpt/data/input.txt, which git ignores.
"""

import hashlib
import ssl
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DATA_FILE = Path(__file__).resolve().parent / "data" / "input.txt"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ssl_context():
    # Some Python builds ship without certificates; certifi comes with transformers.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def main():
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, context=_ssl_context()) as response:
            DATA_FILE.write_bytes(response.read())
    digest = sha256(DATA_FILE)
    if digest != SHA256:
        raise SystemExit(f"{DATA_FILE} has SHA-256 {digest}, expected {SHA256}. Delete it and run again.")
    text = DATA_FILE.read_text(encoding="utf-8")
    print(f"{DATA_FILE}: {len(text):,} characters, {len(set(text))} distinct, SHA-256 matches")


if __name__ == "__main__":
    main()
