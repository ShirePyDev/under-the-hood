"""Tests for control.py. Importing it does not run the control.

Run from the repository root:

    uv run pytest 02_probe_gpt2
"""

from control import plot_control


def rows(start, step):
    out = []
    for layer in range(13):
        r = {"layer": layer}
        for key, value in (("tpr", start + step * layer), ("hard_benign_fpr", 0.3 - 0.02 * layer)):
            r[key], r[f"{key}_ci"] = value, [value - 0.02, value + 0.02]
        out.append(r)
    return out


def test_plot_control_writes_a_figure(tmp_path):
    trained = {"mean": rows(0.85, 0.01), "last": rows(0.30, 0.04)}
    random_init = {"mean": rows(0.40, 0.0), "last": rows(0.20, 0.0)}
    tfidf = {"tpr": 0.92, "hard_benign_fpr": 0.25}
    path = tmp_path / "random_init.png"
    plot_control(trained, random_init, tfidf, n_test=100, n_hard=50, path=path)
    assert path.stat().st_size > 10_000
