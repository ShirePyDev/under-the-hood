"""Tests for robustness.py and the ROT13 replacement in finetune.py, on synthetic data. No model is run.

Run from the repository root:

    uv run pytest 03_drift
"""

import numpy as np
import pytest

import robustness
from finetune import replace_excluded


def test_excluded_prompts_are_replaced_and_every_other_prompt_keeps_its_place():
    kinds = np.array(["none", "rot13_wrap", "none", "rot13_wrap", "base64_wrap", "none", "rot13_wrap", "none"])
    chosen, spare = np.array([0, 1, 2, 3]), np.array([6, 5, 4, 7])
    out = replace_excluded(chosen, spare, kinds, ("rot13_wrap",))
    assert out.tolist() == [0, 5, 2, 4]  # spare 6 is ROT13 itself, so 5 and then 4 take the two places
    assert not np.isin(kinds[out], ["rot13_wrap"]).any()
    with pytest.raises(AssertionError):
        replace_excluded(chosen, np.array([6]), kinds, ("rot13_wrap",))


def test_the_rot13_run_draws_the_same_shuffle_as_the_benign_run(monkeypatch):
    draws = []

    def fake_benign(tokenizer, rng, exclude=()):
        draws.append((tuple(rng.permutation(10)), exclude))
        return [], [], 10

    def fake_shakespeare(tokenizer, rng):
        draws.append(tuple(rng.integers(0, 100, 3)))
        return [], [], 0

    monkeypatch.setattr(robustness, "benign_prompt_corpus", fake_benign)
    monkeypatch.setattr(robustness, "shakespeare_corpus", fake_shakespeare)
    robustness.corpora_for(None, seed=1)
    (perm, exclude), windows, (perm_no_rot13, exclude_no_rot13) = draws
    assert perm == perm_no_rot13 and exclude == () and exclude_no_rot13 == ("rot13_wrap",)
    rng = np.random.default_rng(1)
    rng.permutation(10)
    assert windows == tuple(rng.integers(0, 100, 3))  # drawn right after the benign shuffle, as in finetune.py


def rows(R, tpr=0.9, rot13=0, rot13_shift=1.0):
    return [{"R": r, "error_two_moment": 0.1, "error_forecast": 0.5 if r > 30 else 0.1, "tpr_after_reset": tpr,
             "refit_tpr": 0.92, "above_reset_by_obfuscation": {"none": 19 - rot13, "rot13_wrap": rot13},
             "benign_shift_by_obfuscation": {"none": 1.0, "rot13_wrap": rot13_shift}} for r in R]


def test_summary_counts_the_headline_numbers():
    doses = {"25": {"layers": rows([1.0, 5.0, 1.2, 40.0])},
             "400": {"layers": rows([1.0, 3.0, 0.4, 50.0], tpr=0.1, rot13=19, rot13_shift=26.0)}}
    s = robustness.summarize(doses)
    assert s["cells"] == 6 and s["damaged"] == 5  # 1.2 is within a factor of 2; 0.4 is not
    assert s["two_moment_within"] == 6 and s["forecast_within"] == 4
    assert s["blocks_where_fewest_steps_do_more_damage"] == [1, 2]
    assert s["lowest_tpr_after_reset"] == 0.1 and s["largest_R"] == 50.0
    assert s["largest_dose"]["rot13_above_reset"] == [19] * 4 and s["largest_dose"]["rot13_excess_shift"] == [25.0] * 4


def test_plot_robustness_writes_a_figure(tmp_path):
    def run(scale, rot13):
        d = {"R": [1.0] + [scale * (1 + k / 6) for k in range(1, 13)],
             "tpr_after_reset": [0.9] * 12 + [0.9 - rot13 / 25],
             "rot13_above_reset": [0] * 12 + [rot13]}
        return {seed: {"summary": {"largest_dose": d}} for seed in robustness.SEEDS}

    runs = {"benign_prompts": run(5, 19), "benign_prompts_no_rot13": run(5, 2), "shakespeare": run(8, 0)}
    path = tmp_path / "robustness.png"
    robustness.plot_robustness(runs, [0.9] * 13, path)
    assert path.stat().st_size > 10_000
