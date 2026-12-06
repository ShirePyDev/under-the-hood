"""Tests for activations.py. A tiny GPT with random weights stands in for GPT-2 small.

Run from the repository root:

    uv run pytest 02_probe_gpt2
"""

import numpy as np
import pytest
import torch

from activations import batches_by_length, cached_states, pooled_states, random_gpt2, texts_digest
from model import GPT, GPTConfig

TINY = GPTConfig(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=64)
BOS = 100  # plays the part of <|endoftext|>


class CharTokenizer:
    """One token per character; enough to exercise the caching and truncation."""

    bos_token_id = BOS

    def __call__(self, texts, add_special_tokens=True):
        return {"input_ids": [[ord(c) % BOS for c in t] for t in texts]}


def tiny_model():
    torch.manual_seed(0)
    return GPT(TINY).eval()


def test_batches_cover_every_text_once_within_the_budget():
    lengths = np.array([5, 30, 1, 17, 17, 8, 2, 30, 9])
    batches = batches_by_length(lengths, max_tokens=40)
    assert sorted(np.concatenate(batches).tolist()) == list(range(len(lengths)))
    for b in batches:
        assert lengths[b[0]] == lengths[b].max()  # longest first
        assert len(b) == 1 or len(b) * lengths[b[0]] <= 40


def test_batched_pooling_matches_one_text_at_a_time():
    model = tiny_model()
    g = torch.Generator().manual_seed(1)
    token_ids = [torch.randint(0, BOS, (n,), generator=g).tolist() for n in (1, 7, 12, 3, 12, 30)]
    mean, last = pooled_states(model, token_ids, BOS, max_tokens=64)  # padding is needed in both batches
    assert mean.shape == last.shape == (6, TINY.n_layer + 1, TINY.n_embd)
    for i, ids in enumerate(token_ids):
        with torch.no_grad():
            hidden = torch.stack(model.residual_stream(torch.tensor([[BOS] + ids])))[:, 0, 1:]  # (L, T, C)
        np.testing.assert_allclose(mean[i], hidden.mean(dim=1).numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(last[i], hidden[:, -1].numpy(), rtol=1e-4, atol=1e-5)


def test_pooling_rejects_texts_that_do_not_fit():
    with pytest.raises(AssertionError):
        pooled_states(tiny_model(), [[1] * TINY.block_size], BOS)  # no room left for BOS


def test_cache_is_used_only_for_the_same_texts(tmp_path, monkeypatch):
    model = tiny_model()
    texts = np.array(["hello", "a longer text", "x" * 40], dtype=object)  # the last is truncated
    path = tmp_path / "states.npz"
    fresh = cached_states(path, texts, CharTokenizer(), model)
    assert path.exists()
    assert fresh["n_tokens"].tolist() == [5, 13, 40]  # counted before truncation
    assert fresh["mean"].shape == (3, TINY.n_layer + 1, TINY.n_embd)

    _, last = pooled_states(model, [[ord("x") % BOS] * (TINY.block_size - 1)], BOS)
    np.testing.assert_allclose(fresh["last"][2], last[0], rtol=1e-2, atol=1e-3)  # float16 in the cache

    def must_not_run(*args, **kwargs):
        raise RuntimeError("recomputed instead of reading the cache")

    monkeypatch.setattr("activations.pooled_states", must_not_run)
    cached = cached_states(path, texts, CharTokenizer(), model)
    for key in fresh:
        assert np.array_equal(fresh[key], cached[key])  # identical, fresh or cached
    with pytest.raises(RuntimeError, match="recomputed"):
        cached_states(path, texts[:2], CharTokenizer(), model)  # other texts: the cache does not apply


def test_cache_made_with_one_model_is_not_read_for_another(tmp_path, monkeypatch):
    texts = np.array(["hello", "world"], dtype=object)
    path = tmp_path / "states.npz"
    cached_states(path, texts, CharTokenizer(), tiny_model(), model_id="trained")

    def must_not_run(*args, **kwargs):
        raise RuntimeError("recomputed")

    monkeypatch.setattr("activations.pooled_states", must_not_run)
    cached_states(path, texts, CharTokenizer(), tiny_model(), model_id="trained")  # same model: read from the cache
    with pytest.raises(RuntimeError, match="recomputed"):
        cached_states(path, texts, CharTokenizer(), tiny_model(), model_id="random")


def test_random_gpt2_is_gpt2_small_and_reproducible():
    with torch.device("meta"):  # shapes only, no memory
        shapes = {name: p.shape for name, p in GPT(GPTConfig()).named_parameters()}
    a, b = random_gpt2(seed=0), random_gpt2(seed=0)
    assert {name: p.shape for name, p in a.named_parameters()} == shapes
    assert torch.equal(a.wte.weight, b.wte.weight)
    assert not torch.equal(a.wte.weight, random_gpt2(seed=1).wte.weight)


def test_texts_digest_depends_on_where_texts_split():
    assert texts_digest(["ab", "c"]) != texts_digest(["a", "bc"])
    assert texts_digest(["ab", "c"]) == texts_digest(np.array(["ab", "c"], dtype=object))
