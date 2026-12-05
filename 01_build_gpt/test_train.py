"""Tests for the data handling, the learning-rate schedule and the training loop in train.py."""

import torch

import train
from model import GPT, GPTConfig


def test_encode_decode_round_trip():
    text = "To be, or not to be:\nthat is the question."
    chars, stoi = train.build_vocab(text)
    assert chars == sorted(set(text))
    assert train.decode(train.encode(text, stoi).tolist(), chars) == text


def test_targets_are_inputs_shifted_by_one():
    data = torch.arange(1_000)  # character i has id i, so the next character is always x + 1
    x, y = train.get_batch(data, torch.Generator().manual_seed(0), batch_size=4, block_size=8)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_learning_rate_schedule():
    assert train.lr_at(0) == train.LR / train.WARMUP_STEPS
    assert abs(train.lr_at(train.WARMUP_STEPS) - train.LR) < 1e-12
    assert abs(train.lr_at(train.MAX_STEPS) - train.MIN_LR) < 1e-12


def test_training_lowers_the_loss(monkeypatch):
    # A short run on a text that repeats "abc" must learn the pattern.
    monkeypatch.setattr(train, "MAX_STEPS", 60)
    monkeypatch.setattr(train, "WARMUP_STEPS", 5)
    monkeypatch.setattr(train, "EVAL_EVERY", 30)
    monkeypatch.setattr(train, "EVAL_BATCHES", 5)
    data = torch.arange(3).repeat(1_000)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=3, block_size=train.BLOCK_SIZE, n_layer=1, n_head=2, n_embd=32))
    curve = train.train(model, data, data)
    assert [step for step, _, _ in curve] == [0, 30, 60]
    assert curve[-1][2] < 0.5 * curve[0][2]
