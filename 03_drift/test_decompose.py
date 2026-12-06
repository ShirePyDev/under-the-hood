"""Tests for decompose.py, on synthetic scores and a small probe. No model is run.

Run from the repository root:

    uv run pytest 03_drift
"""

import numpy as np
import pytest
import torch

from decompose import floored_fpr, layer_metrics, plot_drift, translation, two_moment, update_norm
from lab.metrics import threshold_at_fpr
from probe import family_resamples, fit_probe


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
    """Scores of 300 benign and 300 injection test prompts in 150 pairs, before and after an update.

    Every benign score moves by the same shift and stretch. One prompt in ten
    is marked as ROT13-wrapped. The refitted probe scores the updated model as
    the frozen probe scored the original one.
    """
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(300, dtype=int), np.ones(300, dtype=int)]
    before = {"val_benign": rng.normal(0, 1, 2000), "test": rng.normal(3.0 * y, 1.0),
              "hard_benign": rng.normal(0, 1, 200)}
    after = {name: shift + stretch * s for name, s in before.items()}
    after.update({f"refit_{name}": s for name, s in before.items()})
    after["z_shift"] = np.zeros(4)
    kinds = np.array(["none"] * 9 + ["rot13_wrap"])
    ev = {"y_test": y, "test_boot": family_resamples(np.arange(600) // 2, 100, seed=0),
          "obfuscation": kinds[np.arange(600) % 10], "val_obfuscation": kinds[np.arange(2000) % 10]}
    return before, after, ev


class StubProbe(list):
    """Only the weights matter to layer_metrics; this mimics probe[-1].coef_."""

    def __init__(self):
        super().__init__([type("LR", (), {"coef_": np.array([[1.0, 0.0, 0.0, 0.0]])})()])


def test_no_update_means_no_change():
    before, after, ev = synthetic_case()
    T = threshold_at_fpr(before["val_benign"], 0.01)
    r = layer_metrics(StubProbe(), before, after, T, ev)
    assert r["R"] == 1.0 and r["R_forecast"] == 1.0 and r["mean_shift"] == 0.0 and r["cos_w_d"] is None
    assert r["R_ci"] == [1.0, 1.0] and r["threshold_reset"] == r["threshold"]
    assert r["refit_threshold"] == r["threshold"] and r["refit_tpr"] == r["tpr_before"]


def test_a_shift_raises_r_and_the_reset_restores_the_rate():
    before, after, ev = synthetic_case(shift=1.0)
    T = threshold_at_fpr(before["val_benign"], 0.01)
    r = layer_metrics(StubProbe(), before, after, T, ev)
    assert r["R"] > 5  # one standard deviation past a 1% threshold is about 10 times the rate
    assert r["error_two_moment"] < np.log(1.5) and r["error_translation"] < np.log(1.5)  # a pure shift
    assert r["fpr_after_reset"] < 0.03
    assert r["tpr_after"] > r["tpr_before"]
    assert r["mean_shift_sd"] == pytest.approx(1.0 / before["test"][:300].std())


def test_the_forecast_from_validation_prompts_is_exact_when_all_benign_scores_change_alike():
    before, after, ev = synthetic_case(shift=0.8, stretch=1.3)
    r = layer_metrics(StubProbe(), before, after, threshold_at_fpr(before["val_benign"], 0.01), ev)
    assert r["R"] > 5 and r["R_forecast"] == pytest.approx(r["R"]) and r["error_forecast"] < 1e-9


def test_a_refit_that_reads_like_the_frozen_probe_has_the_same_operating_point():
    before, after, ev = synthetic_case(shift=1.0)
    after.update({f"refit_{name}": after[name] for name in ("val_benign", "test", "hard_benign")})
    r = layer_metrics(StubProbe(), before, after, threshold_at_fpr(before["val_benign"], 0.01), ev)
    assert r["refit_threshold"] == r["threshold_reset"] and r["refit_tpr"] == r["tpr_after_reset"]
    assert r["refit_auroc"] == r["auroc_after"]


def test_a_benign_subgroup_that_moves_far_sets_the_reset_threshold():
    before, after, ev = synthetic_case()
    T = threshold_at_fpr(before["val_benign"], 0.01)
    rot13_val = ev["val_obfuscation"] == "rot13_wrap"
    rot13_test = (ev["obfuscation"] == "rot13_wrap") & (ev["y_test"] == 0)
    after["val_benign"] = after["val_benign"] + 10 * rot13_val  # far above every injection
    after["test"] = after["test"] + 10 * rot13_test
    r = layer_metrics(StubProbe(), before, after, T, ev)
    assert set(r["above_reset_by_obfuscation"]) == {"rot13_wrap"}  # the subgroup fills the top 1%
    assert r["tpr_after_reset"] < 0.05
    assert r["tpr_after_reset_plain"] > 0.6 and r["fpr_after_reset_plain"] < 0.04
    assert r["fpr_after_reset_plain_on_obfuscated"] == 1.0
    assert r["benign_shift_by_obfuscation"] == {"none": 0.0, "rot13_wrap": pytest.approx(10.0)}


def test_plot_drift_writes_a_figure(tmp_path):
    def rows(scale):
        out = []
        for k in range(13):
            R = 1.0 if k == 0 else scale * (1 + k / 6)
            out.append({"R": R, "R_ci": [R / 1.2, R * 1.2], "R_two_moment": R * 1.1, "R_translation": R ** 0.5,
                        "tpr_before": 0.9, "tpr_after_reset": 0.9 / scale, "refit_tpr": 0.9})
        return out

    results = {"benign_prompts": {"25": {"layers": rows(1.0)}, "100": {"layers": rows(1.2)},
                                  "400": {"layers": rows(1.5)}},
               "shakespeare": {"25": {"layers": rows(1.5)}, "100": {"layers": rows(3)}, "400": {"layers": rows(6)}}}
    path = tmp_path / "drift.png"
    plot_drift(results, path)
    assert path.stat().st_size > 10_000
