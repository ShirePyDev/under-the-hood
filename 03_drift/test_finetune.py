"""Tests for finetune.py, on a tiny GPT with random weights and toy sequences.

Run from the repository root:

    uv run pytest 03_drift
"""

import numpy as np
import pytest
import torch

import pids_data
from finetune import lr_at, mean_loss, to_batch, train, unused_benign
from lora import add_lora
from model import GPT, GPTConfig

TINY = GPTConfig(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=64)


def test_learning_rate_warms_up_then_stays_constant():
    assert lr_at(1, lr=1.0, warmup=10) == pytest.approx(0.1)
    assert lr_at(10, lr=1.0, warmup=10) == 1.0
    assert lr_at(400, lr=1.0, warmup=10) == 1.0


def test_unused_benign_prompts_are_exactly_the_benign_ones_the_probe_never_saw():
    labels = np.random.default_rng(0).permutation(np.r_[np.zeros(400, dtype=int), np.ones(600, dtype=int)])
    used = pids_data.stratified_indices(labels, 300, seed=0)
    unused = unused_benign(labels, n_train=300, seed=0)
    assert not set(unused) & set(used)
    assert set(unused) | set(used[labels[used] == 0]) == set(np.flatnonzero(labels == 0))
    assert (labels[unused] == 0).all()


def test_batches_pad_targets_with_the_index_the_loss_ignores():
    x, y = to_batch([[5, 6, 7, 8], [9, 10]])
    assert x.tolist() == [[5, 6, 7], [9, 0, 0]]
    assert y.tolist() == [[6, 7, 8], [10, -100, -100]]


def test_padding_does_not_change_the_loss():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    short, long = [3, 4, 5, 6], [7, 8, 9, 10, 11, 12, 13]
    separate = (mean_loss(model, [short]) * 3 + mean_loss(model, [long]) * 6) / 9
    assert mean_loss(model, [short, long]) == pytest.approx(separate, rel=1e-5)


def test_training_lowers_the_held_out_loss_and_saves_every_dose():
    torch.manual_seed(0)
    model = add_lora(GPT(TINY), rank=4, alpha=8, dropout=0.0)
    rng = np.random.default_rng(0)

    def pattern(n):  # each token is followed by the next one, modulo 20: easy to learn
        starts = rng.integers(0, 20, n)
        return [[(s + i) % 20 for i in range(17)] for s in starts]

    saved = []
    losses, held = train(model, pattern(60 * 4), {"pattern": pattern(16)}, doses=(10, 60), batch=4, micro_batch=2,
                         lr=1e-2, warmup=5, save_adapter=lambda step, state: saved.append((step, len(state))))
    assert len(losses) == 60
    start, after_10, after_60 = held["pattern"]
    assert after_60 < after_10 < start
    assert after_60 < start - 0.5  # nats: from about ln 101 toward ln 20, the tokens the pattern uses
    assert saved == [(10, 2 * 4 * TINY.n_layer), (60, 2 * 4 * TINY.n_layer)]
