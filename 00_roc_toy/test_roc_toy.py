"""Tests for roc_toy.py: how each function behaves, and whether the measured rates
agree with the closed-form Gaussian predictions.

Run from the repository root:

    uv run pytest 00_roc_toy

roc_toy.py must provide make_data, fit_detector, threshold_at_fpr, rates and
rotate, and must call main() only under `if __name__ == "__main__":`, so that
importing it here does not run the experiment.
"""

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

import roc_toy


def test_make_data_shapes_and_labels():
    x_train, y_train, x_cal, x_benign, x_attack = roc_toy.make_data(np.random.default_rng(0))
    assert x_train.shape == (4000, 2)
    assert y_train.shape == (4000,)
    assert (y_train == 0).sum() == 2000 and (y_train == 1).sum() == 2000
    assert x_cal.shape == (1000, 2)
    assert x_benign.shape == (20000, 2)
    assert x_attack.shape == (20000, 2)


def test_make_data_class_means():
    x_train, y_train, x_cal, x_benign, x_attack = roc_toy.make_data(np.random.default_rng(0))
    assert np.allclose(x_train[y_train == 0].mean(axis=0), [0, 0], atol=0.1)
    assert np.allclose(x_train[y_train == 1].mean(axis=0), [2, 0], atol=0.1)
    assert np.allclose(x_cal.mean(axis=0), [0, 0], atol=0.15)
    assert np.allclose(x_benign.mean(axis=0), [0, 0], atol=0.05)
    assert np.allclose(x_attack.mean(axis=0), [2, 0], atol=0.05)


def test_calibration_data_is_not_training_data():
    x_train, _, x_cal, _, _ = roc_toy.make_data(np.random.default_rng(0))
    assert not np.isin(x_cal[:, 0], x_train[:, 0]).any()


def test_make_data_follows_the_generator():
    a = roc_toy.make_data(np.random.default_rng(0))
    b = roc_toy.make_data(np.random.default_rng(0))
    c = roc_toy.make_data(np.random.default_rng(1))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_fit_detector_is_default_logistic_regression():
    x_train, y_train, *_ = roc_toy.make_data(np.random.default_rng(0))
    clf = roc_toy.fit_detector(x_train, y_train)
    assert isinstance(clf, LogisticRegression)
    assert clf.get_params() == LogisticRegression().get_params()
    assert clf.decision_function(x_train).shape == (4000,)


def test_threshold_with_distinct_scores():
    scores = np.random.default_rng(1).permutation(1000).astype(float)
    assert roc_toy.threshold_at_fpr(scores, 0.01) == 990.0


def test_threshold_with_a_tie_at_the_boundary():
    # Nine high scores, then two tied at 50. Taking 50 would flag 11 of 1,000.
    scores = np.concatenate([np.arange(100.0, 109.0), [50.0, 50.0], np.zeros(989)])
    assert roc_toy.threshold_at_fpr(scores, 0.01) == 100.0


def test_threshold_is_the_smallest_valid_calibration_score():
    scores = np.random.default_rng(2).standard_normal(1000)
    T = roc_toy.threshold_at_fpr(scores, 0.01)
    assert T in scores
    assert np.mean(scores >= T) <= 0.01
    next_lower = scores[scores < T].max()
    assert np.mean(scores >= next_lower) > 0.01


def test_rates_on_a_hand_checked_example():
    s_benign = np.array([0.0, 1.0, 2.0, 3.0])
    s_attack = np.array([2.0, 3.0, 4.0, 5.0])
    auroc, fpr, tpr = roc_toy.rates(s_benign, s_attack, 3.0)
    assert auroc == pytest.approx(14 / 16)  # a tied pair counts one half
    assert fpr == pytest.approx(1 / 4)  # a score equal to T is flagged
    assert tpr == pytest.approx(3 / 4)


def test_rotate_is_counterclockwise():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(roc_toy.rotate(x, 90), [[0.0, 1.0], [-1.0, 0.0]])


def test_rotate_keeps_shape_and_lengths():
    x = np.random.default_rng(3).standard_normal((500, 2))
    y = roc_toy.rotate(x, 30)
    assert y.shape == (500, 2)
    assert np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1))
    assert np.allclose(roc_toy.rotate(y, -30), x)


def test_sanity_threshold_on_standard_normal_scores():
    scores = np.random.default_rng(0).standard_normal(100_000)
    assert roc_toy.threshold_at_fpr(scores, 0.01) == pytest.approx(2.326, abs=0.05)


def test_sanity_false_positive_rate_after_a_shift():
    rng = np.random.default_rng(0)
    s_benign = rng.standard_normal(100_000) + 1.0
    s_attack = rng.standard_normal(100_000) + 4.0
    _, fpr, _ = roc_toy.rates(s_benign, s_attack, 2.326)
    assert fpr == pytest.approx(0.092, abs=0.004)


def test_gaussian_rates_on_known_values():
    T = norm.isf(0.01)
    auroc, fpr, tpr = roc_toy.gaussian_rates(0.0, 1.0, 2.0, 1.0, T)
    assert auroc == pytest.approx(norm.cdf(2 / np.sqrt(2)))
    assert fpr == pytest.approx(0.01)
    assert tpr == pytest.approx(norm.sf(T - 2.0))


def test_measured_rates_agree_with_the_gaussian_formulas():
    # With 20,000 inputs per class the standard error is at most about 0.0035
    # for a rate and 0.002 for AUROC, so these tolerances are about 4 standard errors.
    _, _, _, measured, predicted = roc_toy.run()
    for name in roc_toy.CHANGES:
        m, p = measured[name], predicted[name]
        assert m["auroc"] == pytest.approx(p["auroc"], abs=0.005)
        assert m["fpr"] == pytest.approx(p["fpr"], abs=0.004)
        assert m["tpr"] == pytest.approx(p["tpr"], abs=0.015)
