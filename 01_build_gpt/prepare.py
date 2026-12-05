"""Download Tiny Shakespeare (1.1 MB of plain text) and check that it is the expected file.

Run from the repository root:

    uv run python 01_build_gpt/prepare.py

The text goes to 01_build_gpt/data/input.txt, which git ignores.
"""

from pathlib import Path

from lab.download import fetch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DATA_FILE = Path(__file__).resolve().parent / "data" / "input.txt"


def main():
    fetch(URL, DATA_FILE, SHA256)
    text = DATA_FILE.read_text(encoding="utf-8")
    print(f"{DATA_FILE}: {len(text):,} characters, {len(set(text))} distinct, SHA-256 matches")


if __name__ == "__main__":
    main()
