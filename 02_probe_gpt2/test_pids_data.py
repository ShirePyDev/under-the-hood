"""Tests for pids_data.py. They use small files written here, not the benchmark.

Run from the repository root:

    uv run pytest 02_probe_gpt2
"""

import csv

import numpy as np

from pids_data import FILES, read_split, select, stratified_subsample

COLUMNS = ["parent_seed_id", "text", "label", "source", "obfuscation"]


def write_split(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(dict(zip(COLUMNS, row)) for row in rows)


def test_read_split_drops_rows_without_text(tmp_path):
    path = tmp_path / "split.csv"
    write_split(path, [
        ("s1", "Summarise this article in two lines.", "0", "alpaca", "none"),
        ("s2", "   ", "0", "lmsys", "none"),  # the public release removes some texts
        ("s3", 'A text with a comma, a "quote"\nand a new line.', "1", "template", "zero_width"),
    ])
    columns, dropped = read_split(path)
    assert dropped == 1
    assert columns["text"].tolist() == ["Summarise this article in two lines.",
                                        'A text with a comma, a "quote"\nand a new line.']
    assert columns["label"].tolist() == [0, 1]
    assert columns["family"].tolist() == ["s1", "s3"]
    assert columns["source"].tolist() == ["alpaca", "template"]
    assert columns["obfuscation"].tolist() == ["none", "zero_width"]


def test_stratified_subsample_keeps_proportions_and_is_reproducible():
    columns = {"text": np.array([f"prompt {i}" for i in range(1000)], dtype=object),
               "label": np.r_[np.zeros(300, dtype=int), np.ones(700, dtype=int)]}
    a = stratified_subsample(columns, 100, seed=0)
    assert len(a["text"]) == 100
    assert a["label"].sum() == 70
    assert len(set(a["text"])) == 100  # no prompt drawn twice
    assert np.array_equal(a["text"], stratified_subsample(columns, 100, seed=0)["text"])
    assert not np.array_equal(a["text"], stratified_subsample(columns, 100, seed=1)["text"])


def test_select_takes_the_same_rows_from_every_column():
    columns = {"text": np.array(["a", "b", "c"], dtype=object), "label": np.array([0, 1, 0])}
    picked = select(columns, columns["label"] == 0)
    assert picked["text"].tolist() == ["a", "c"]
    assert picked["label"].tolist() == [0, 0]


def test_every_file_has_a_pinned_checksum():
    assert set(FILES) == {"train", "val", "test", "hard_benign"}
    for relative, digest in FILES.values():
        assert relative.endswith(".csv")
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")
