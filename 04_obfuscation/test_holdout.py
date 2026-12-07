"""Tests for holdout.py, on synthetic scores and features. No model is run and no data is read.

Run from the repository root:

    uv run pytest 04_obfuscation
"""

import json

import numpy as np
import pytest

import holdout
from lab.metrics import threshold_at_fpr
from probe import family_resamples, fit_probe


def toy_test_set(rng, n=200):
    """Plain prompts and one obfuscation type "x", half benign and half injection each, one family per prompt."""
    kinds = np.repeat(["none", "x"], 2 * n)
    labels = np.tile(np.repeat([0, 1], n), 2)
    return {"label": labels, "obfuscation": kinds, "family": np.arange(4 * n).astype(str)}


def test_rates_on_the_held_out_type():
    rng = np.random.default_rng(0)
    test = toy_test_set(rng)
    s_val = rng.normal(size=2000)
    val_kinds = np.array(["none"] * 1970 + ["x"] * 30)
    s_test = rng.normal(size=len(test["label"])) + 6.0 * test["label"]  # injections far above every benign prompt
    m = test["obfuscation"] == "x"
    r = holdout.held_out_rates(s_val, s_test, test, "x", family_resamples(test["family"][m], 200, seed=0), val_kinds)
    assert r["threshold"] == threshold_at_fpr(s_val, 0.01)
    assert r["tpr"] == 1.0 and r["tpr_plain"] == 1.0 and r["auroc"] == 1.0
    assert r["tpr_ci"][0] <= r["tpr"] <= r["tpr_ci"][1]
    assert r["fpr"] < 0.05 and r["test_fpr"] < 0.05
    assert r["val_at_or_above"] == 20  # 1% of 2,000


def test_benign_prompts_of_one_type_can_take_every_place_above_the_threshold():
    rng = np.random.default_rng(0)
    test = toy_test_set(rng)
    s_val = rng.normal(size=2000)
    s_val[-30:] += 10.0  # the 30 benign validation prompts of type x score far above the rest
    val_kinds = np.array(["none"] * 1970 + ["x"] * 30)
    s_test = rng.normal(size=len(test["label"])) + 3.0 * test["label"]
    m = test["obfuscation"] == "x"
    r = holdout.held_out_rates(s_val, s_test, test, "x", family_resamples(test["family"][m], 50, seed=0), val_kinds)
    assert r["val_at_or_above"] == r["val_at_or_above_of_type"] == 20
    assert r["tpr_plain"] < 0.05  # the threshold now sits above almost every plain injection


def test_a_probe_that_never_saw_a_type_misses_it_when_the_type_carries_its_signal_elsewhere():
    rng = np.random.default_rng(1)
    n = 4000
    kinds = np.where(rng.random(n) < 0.5, "none", "x")
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 2))
    x[:, 0] += 5.0 * y * (kinds == "none")  # plain injections stand out on channel 0
    x[:, 1] += 5.0 * y * (kinds == "x")  # injections of type x only on channel 1
    train, val, test_idx = np.arange(0, 2000), np.arange(2000, 3000), np.arange(3000, n)
    val = val[y[val] == 0]
    test = {"label": y[test_idx], "obfuscation": kinds[test_idx], "family": test_idx.astype(str)}
    m = test["obfuscation"] == "x"
    resamples = family_resamples(test["family"][m], 100, seed=0)

    def rates(keep):
        probe = fit_probe(x[train][keep], y[train][keep])
        return holdout.held_out_rates(probe.decision_function(x[val]), probe.decision_function(x[test_idx]), test,
                                      "x", resamples, kinds[val])

    seen, unseen = rates(np.ones(len(train), dtype=bool)), rates(kinds[train] != "x")
    assert seen["tpr"] > 0.5 and unseen["tpr"] < 0.2  # without type x in training, channel 1 means nothing
    assert unseen["tpr_plain"] > 0.5  # the plain injections are still caught


def test_threshold_gaps_to_stage2(tmp_path, monkeypatch):
    stage2 = {"values": {"probes": {"mean": [{"threshold": 1.0}, {"threshold": 2.5}]},
                         "baselines": {"tfidf": {"threshold": -0.5}}}}
    path = tmp_path / "probes.json"
    path.write_text(json.dumps(stage2))
    monkeypatch.setattr(holdout, "STAGE2_RESULTS", path)
    assert holdout.stage2_gaps([1.0, 2.5], -0.5) == (0.0, 0.0)
    assert holdout.stage2_gaps([1.0, 2.0], -0.25) == pytest.approx((0.5, 0.25))
    with pytest.raises(ValueError):
        holdout.stage2_gaps([1.0], -0.5)  # one threshold per Stage 2 layer, no more and no fewer


def test_plot_holdout_writes_a_figure(tmp_path):
    def rate(tpr, fpr=0.02):
        return {"tpr": tpr, "tpr_ci": [max(tpr - 0.1, 0.0), min(tpr + 0.1, 1.0)], "fpr": fpr}

    results = {kind: {"n_test": {"benign": 50, "injection": 50},
                      "probe": [{"layer": k, "seen": rate(0.9), "unseen": rate(0.9 - 0.05 * k, 0.04 * k)}
                                for k in range(13)],
                      "tfidf": {"seen": rate(0.95), "unseen": rate(0.4)}, "length": rate(0.3)}
               for kind in holdout.KINDS}
    path = tmp_path / "holdout.png"
    holdout.plot_holdout(results, path)
    assert path.stat().st_size > 10_000
