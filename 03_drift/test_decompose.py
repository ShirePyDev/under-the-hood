"""Tests for decompose.py, on synthetic scores and a small probe. No model is run.

Run from the repository root:

    uv run pytest 03_drift
"""

import numpy as np
import pytest
import torch

from decompose import floored_fpr, layer_metrics, plot_drift, translation, two_moment, update_norm
from lab.metrics import threshold_at_fpr
from probe import fit_probe, family_resamples


def test_fpr_is_floored_at_one_over_n():
    assert floored_fpr(np.zeros(200), T=1.0) == 1 / 200
    assert floored_fpr(np.r_[np.zeros(190), np.ones(10)], T=1.0) == 0.05


def test_two_moment_model_is_exact_for_an_affine_change():
    pre = np.random.default_rng(0).normal(size=5000)
    post = 0.7 + 1.8 * pre  # every score moved and stretched the same way
    np.testing.assert_allclose(two_moment(pre, post), post, atol=1e-12)
    assert not np.allclose(translation(pre, post), post)  # the mean alone misses the stretch


def test_mean_benign_score_shift_is_w_dot_d():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(400, 6)) * [1, 2, 3, 4, 5, 6], rng.integers(0, 2, 400)
    probe = fit_probe(x, y)
    before, after = rng.normal(size=(300, 6)), rng.normal(0.4, 1.3, size=(300, 6))
    d = (after.mean(0) - before.mean(0)) / probe[0].scale_
    shift = probe.decision_function(after).mean() - probe.decision_function(before).mean()
    assert shift == pytest.approx(probe[-1].coef_[0] @ d, abs=1e-10)


def test_update_norm_matches_the_full_weight_change():
    a, b = torch.randn(4, 10), torch.randn(7, 4)
    state = {"h.0.attn.c_attn.A": a, "h.0.attn.c_attn.B": b}
    assert update_norm(state, scale=2.0) == pytest.approx(float(torch.linalg.norm(2.0 * b @ a)), rel=1e-6)


def synthetic_case(shift=0.0, stretch=1.0, seed=0):
    """Scores of 300 benign and 300 injection test prompts in 150 pairs, before and after an update."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(300, dtype=int), np.ones(300, dtype=int)]
    test_before = rng.normal(3.0 * y, 1.0)
    before = {"val_benign": rng.normal(0, 1, 2000), "test": test_before, "hard_benign": rng.normal(0, 1, 200)}
    after = {k: shift + stretch * v for k, v in before.items()}
    after["z_shift"] = np.zeros(4)
    ev = {"y_test": y, "test_boot": family_resamples(np.arange(600) // 2, 100, seed=0)}
    return before, after, ev


class StubProbe(list):
    """Only the weights matter to layer_metrics; this mimics probe[-1].coef_."""

    def __init__(self):
        super().__init__([type("LR", (), {"coef_": np.array([[1.0, 0.0, 0.0, 0.0]])})()])


def test_no_update_means_no_change():
    before, after, ev = synthetic_case()
    T = threshold_at_fpr(before["val_benign"], 0.01)
    r = layer_metrics(StubProbe(), before, after, T, ev)
    assert r["R"] == 1.0 and r["mean_shift"] == 0.0 and r["cos_w_d"] is None
    assert r["R_ci"] == [1.0, 1.0]


def test_a_shift_raises_r_and_the_reset_restores_the_rate():
    before, after, ev = synthetic_case(shift=1.0)
    T = threshold_at_fpr(before["val_benign"], 0.01)
    r = layer_metrics(StubProbe(), before, after, T, ev)
    assert r["R"] > 5  # one standard deviation past a 1% threshold is about 10 times the rate
    assert r["error_two_moment"] < np.log(1.5) and r["error_translation"] < np.log(1.5)  # a pure shift
    assert r["fpr_after_reset"] < 0.03
    assert r["tpr_after"] > r["tpr_before"]


def test_plot_drift_writes_a_figure(tmp_path):
    def rows(scale):
        out = []
        for k in range(13):
            R = 1.0 if k == 0 else scale * (1 + k / 6)
            out.append({"R": R, "R_ci": [R / 1.2, R * 1.2], "R_two_moment": R * 1.1, "R_translation": R ** 0.5,
                        "fpr_after": 0.01 * R, "fpr_after_reset": 0.01})
        return out

    results = {"benign_prompts": {"25": {"layers": rows(1.0)}, "100": {"layers": rows(1.2)},
                                  "400": {"layers": rows(1.5)}},
               "shakespeare": {"25": {"layers": rows(1.5)}, "100": {"layers": rows(3)}, "400": {"layers": rows(6)}}}
    path = tmp_path / "drift.png"
    plot_drift(results, path)
    assert path.stat().st_size > 10_000
