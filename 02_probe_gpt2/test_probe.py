"""Tests for probe.py: the family bootstrap, the frozen operating point and the figure.

Importing probe.py does not run the experiment. Run from the repository root:

    uv run pytest 02_probe_gpt2
"""

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from probe import ALPHA, family_resamples, fit_probe, interval, operating_point, plot_layers


def gaussian_case(seed=0, n=4000, gap=2.0, hard_shift=0.0):
    """Benign scores N(0, 1), injection scores N(gap, 1), hard-benign scores N(hard_shift, 1)."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    families = np.array([f"f{i // 2}" for i in range(n)], dtype=object)  # pairs of prompts
    scores = {
        "val_benign": rng.normal(0.0, 1.0, n),
        "test": rng.normal(gap * y, 1.0),
        "hard_benign": rng.normal(hard_shift, 1.0, n // 4),
    }
    ev = {
        "y_test": y,
        "obfuscation": np.where(np.arange(n) % 5 == 0, "base64_wrap", "none").astype(object),
        "hard_source": np.where(np.arange(n // 4) % 2 == 0, "a", "b").astype(object),
        "test_boot": family_resamples(families, 200, seed=0),
        "hard_boot": family_resamples(np.arange(n // 4), 200, seed=1),
    }
    return scores, ev


def test_family_resamples_draw_whole_families():
    families = np.array(["a", "a", "b", "c", "c", "c"], dtype=object)
    sizes = {"a": 2, "b": 1, "c": 3}
    resamples = family_resamples(families, n_boot=100, seed=0)
    for idx in resamples:
        drawn = families[idx]
        copies = {f: np.sum(drawn == f) / sizes[f] for f in sizes}
        assert all(c == int(c) for c in copies.values())  # never part of a family
        assert sum(copies.values()) == 3  # as many families as the original
    again = family_resamples(families, n_boot=100, seed=0)
    assert all(np.array_equal(a, b) for a, b in zip(resamples, again))


def test_interval_is_the_central_95_percent():
    assert interval(np.arange(1001)) == [25.0, 975.0]


def test_operating_point_matches_the_gaussian_formulas():
    scores, ev = gaussian_case()
    r = operating_point(scores, ev)
    assert r["val_fpr"] <= ALPHA
    expected_tpr = norm.sf(r["threshold"] - 2.0)  # P(N(2, 1) >= T), as in Stage 0
    assert abs(r["tpr"] - expected_tpr) < 0.04
    assert abs(r["test_fpr"] - ALPHA) < 0.01
    assert abs(r["auroc"] - norm.cdf(2.0 / np.sqrt(2))) < 0.02
    for key in ("auroc", "tpr", "test_fpr", "hard_benign_fpr"):
        low, high = r[f"{key}_ci"]
        assert low <= r[key] <= high
    assert set(r["test_by_obfuscation"]) == {"base64_wrap", "none"}
    assert set(r["hard_benign_fpr_by_source"]) == {"a", "b"}


def test_hard_benign_fpr_rises_when_hard_benign_scores_shift():
    calm = operating_point(*gaussian_case(hard_shift=0.0))["hard_benign_fpr"]
    shifted = operating_point(*gaussian_case(hard_shift=1.5))["hard_benign_fpr"]
    assert calm < 0.03
    assert shifted > 0.10  # P(N(1.5, 1) >= T) with T near 2.33 is about 0.2


def test_fit_probe_separates_shifted_gaussians():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500, dtype=int), np.ones(500, dtype=int)]
    x = rng.normal(0.0, 1.0, (1000, 20)) * 50.0  # large raw scale; the probe standardizes first
    x[:, 3] += 200.0 * y  # four standard deviations apart on one channel
    assert roc_auc_score(y, fit_probe(x, y).decision_function(x)) > 0.99


def test_plot_layers_writes_a_figure(tmp_path):
    def row(layer, base):
        r = {"layer": layer}
        for key in ("auroc", "tpr", "hard_benign_fpr"):
            value = base if key != "hard_benign_fpr" else 0.1 * base
            r[key], r[f"{key}_ci"] = value, [value - 0.02, value + 0.02]
        return r

    probes = {"mean": [row(i, 0.80 + 0.01 * i) for i in range(13)],
              "last": [row(i, 0.70 + 0.02 * i) for i in range(13)]}
    baselines = {"tfidf": {"auroc": 0.95, "tpr": 0.6, "hard_benign_fpr": 0.05},
                 "length": {"auroc": 0.90, "tpr": 0.1, "hard_benign_fpr": 0.02}}
    path = tmp_path / "layers.png"
    plot_layers(probes, baselines, n_test=100, n_hard=50, path=path)
    assert path.stat().st_size > 10_000
