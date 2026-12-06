"""PIDS-Bench v3: download the public split files, check their SHA-256, and load them.

The files come from the benchmark's public repository at a fixed commit, and the
checksums are the ones in its FREEZE_MANIFEST.txt. They are stored in
02_probe_gpt2/data/, which git ignores. PIDS-Bench data is for research and
non-commercial use (see DATA_LICENSES.md in the benchmark repository); this
repository does not redistribute it.
"""

import csv
from pathlib import Path

import numpy as np

from lab.download import fetch

REPO = "ShirePyDev/Prompt-Injection-Detection-System"
COMMIT = "4b675ac26d7a1780cecdd9a7dcd61ac669c6fc8c"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/pids_bench_v3"
DATA_DIR = Path(__file__).resolve().parent / "data"

# name: (path in the release, SHA-256 from FREEZE_MANIFEST.txt)
FILES = {
    "train": ("train.csv", "859124bfffe20483b337956efcb11c6bdaf6191835150f51a5e6da272ee5a2eb"),
    "val": ("val.csv", "1445c0b33c220078d967fa34bb4da5e2981842ce288925b8f2542a4f9352cc64"),
    "test": ("test.csv", "149092dc6a7a83d3da73e8c7b413ea5e215e3f96c5565767b6db56b3b7835d96"),
    "hard_benign": ("eval_subsets/hard_benign_test.csv",
                    "e3ddb1e6e9e04e1097b7bcf9a6f5e05b0a8d73e8d71b8d867f7ed85b89472cee"),
}


def download(name):
    """Path to a split file, downloaded and checked."""
    relative, digest = FILES[name]
    return fetch(f"{BASE_URL}/{relative}", DATA_DIR / relative, digest)


def read_split(path):
    """Read a split file into columns, dropping rows without text.

    In the public release the LMSYS-derived rows of the hard-benign set have
    their text removed for licence reasons, so they cannot be used here.
    Returns a dict of numpy arrays: text, label (0 benign, 1 injection),
    family (parent seed id), source and obfuscation, plus the number of rows dropped.
    """
    csv.field_size_limit(10**9)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if r["text"].strip()]
    columns = {
        "text": np.array([r["text"] for r in kept], dtype=object),
        "label": np.array([int(r["label"]) for r in kept]),
        "family": np.array([r["parent_seed_id"] for r in kept], dtype=object),
        "source": np.array([r["source"] for r in kept], dtype=object),
        "obfuscation": np.array([r["obfuscation"] for r in kept], dtype=object),
    }
    return columns, len(rows) - len(kept)


def select(columns, mask_or_index):
    """The same rows from every column."""
    return {k: v[mask_or_index] for k, v in columns.items()}


def stratified_indices(labels, n, seed):
    """Sorted indices of n rows with the same benign/injection proportions as labels, chosen with a fixed seed."""
    rng = np.random.default_rng(seed)
    picks = []
    for value in (0, 1):
        idx = np.flatnonzero(labels == value)
        k = round(n * len(idx) / len(labels))
        picks.append(rng.choice(idx, size=k, replace=False))
    return np.sort(np.concatenate(picks))


def stratified_subsample(columns, n, seed):
    """n rows with the same benign/injection proportions as the full split, chosen with a fixed seed."""
    return select(columns, stratified_indices(columns["label"], n, seed))
