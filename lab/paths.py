"""Let one stage use another stage's code, for example Stage 2 uses the GPT-2 built in Stage 1."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def use_stage(folder: str):
    """Put a stage folder on the import path: after use_stage("01_build_gpt"), `from model import GPT` works."""
    path = str(REPO_ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)
