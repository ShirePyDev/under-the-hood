"""Tests for model.py and check_gpt2.py.

They need no internet: the Hugging Face model built here has random weights,
which is enough to check that the architecture and the weight loading match.
check_gpt2.py repeats the comparison with OpenAI's real weights.

Run from the repository root:

    uv run pytest 01_build_gpt
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from check_gpt2 import GPT2_SMALL_PARAMS, compare
from model import GPT, GPTConfig, from_hf

TINY = GPTConfig(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=64)


def random_ids(batch, length, seed=0):
    return torch.randint(0, TINY.vocab_size, (batch, length), generator=torch.Generator().manual_seed(seed))


@pytest.fixture
def tiny_hf():
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=TINY.vocab_size, n_positions=TINY.block_size, n_layer=TINY.n_layer,
                        n_head=TINY.n_head, n_embd=TINY.n_embd)
    return GPT2LMHeadModel(config).eval()


def test_output_shapes_and_residual_stream():
    model = GPT(TINY).eval()
    ids = random_ids(3, 20)
    logits, loss, hidden = model(ids, ids)
    assert logits.shape == (3, 20, TINY.vocab_size)
    assert loss.ndim == 0
    assert len(hidden) == TINY.n_layer + 1
    assert all(h.shape == (3, 20, TINY.n_embd) for h in hidden)


def test_attention_is_causal():
    model = GPT(TINY).eval()
    ids = random_ids(1, 20)
    changed = ids.clone()
    changed[0, 10] = (ids[0, 10] + 1) % TINY.vocab_size
    before, _, _ = model(ids)
    after, _, _ = model(changed)
    assert torch.equal(before[:, :10], after[:, :10])  # earlier positions cannot see token 10
    assert not torch.allclose(before[:, 10:], after[:, 10:])


def test_embedding_and_unembedding_are_tied():
    model = GPT(TINY)
    assert model.lm_head.weight is model.wte.weight


def test_gpt2_small_parameter_count():
    with torch.device("meta"):  # shapes only, no memory
        model = GPT(GPTConfig())
    assert model.num_params() == GPT2_SMALL_PARAMS


def test_matches_hugging_face_gpt2(tiny_hf):
    ours = from_hf(tiny_hf)
    diff = compare(ours, tiny_hf, random_ids(1, 32))
    assert diff["logits"] < 1e-5
    assert max(diff["hidden_states"]) < 1e-5
    assert len(diff["hidden_states"]) == TINY.n_layer + 1
    assert diff["same_next_token"]


def test_generate_appends_tokens_reproducibly():
    model = GPT(TINY).eval()
    start = random_ids(1, 5)
    a = model.generate(start, 10, generator=torch.Generator().manual_seed(0))
    b = model.generate(start, 10, generator=torch.Generator().manual_seed(0))
    assert a.shape == (1, 15)
    assert torch.equal(a[:, :5], start)
    assert torch.equal(a, b)


def test_residual_stream_matches_forward():
    model = GPT(TINY).eval()
    ids = random_ids(2, 12)
    _, _, hidden = model(ids)
    stream = model.residual_stream(ids)
    assert len(stream) == len(hidden)
    assert all(torch.equal(a, b) for a, b in zip(stream, hidden))
