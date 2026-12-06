"""Tests for lora.py, on a tiny GPT with random weights.

Run from the repository root:

    uv run pytest 03_drift
"""

import copy

import torch

from lab.paths import use_stage
from lora import TARGETS, LoRALinear, add_lora, load_lora, lora_state, merge_lora

use_stage("01_build_gpt")
from model import GPT, GPTConfig  # noqa: E402

TINY = GPTConfig(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=64)
RANK, ALPHA = 4, 8


def tiny_pair():
    """A tiny GPT and a copy of it with LoRA added."""
    torch.manual_seed(0)
    base = GPT(TINY).eval()
    return base, add_lora(copy.deepcopy(base), RANK, ALPHA, dropout=0.1).eval()


def ids(seed=1):
    return torch.randint(0, TINY.vocab_size, (2, 12), generator=torch.Generator().manual_seed(seed))


def perturb(model):
    """Give every B a non-zero value, as training would."""
    torch.manual_seed(2)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.B.data.normal_(0, 0.05)


def test_lora_starts_exactly_at_the_original_model():
    base, tuned = tiny_pair()
    with torch.no_grad():
        assert torch.equal(base(ids())[0], tuned(ids())[0])


def test_only_the_lora_factors_train():
    _, tuned = tiny_pair()
    trainable = [name for name, p in tuned.named_parameters() if p.requires_grad]
    assert len(trainable) == 2 * len(TARGETS) * TINY.n_layer
    assert all(name.endswith((".A", ".B")) for name in trainable)
    tuned.train()
    _, loss, _ = tuned(ids(), ids(3))
    loss.backward()
    assert all(p.grad is not None for p in tuned.parameters() if p.requires_grad)
    assert all(p.grad is None for p in tuned.parameters() if not p.requires_grad)


def test_merging_keeps_the_function():
    _, tuned = tiny_pair()
    perturb(tuned)
    with torch.no_grad():
        before = tuned(ids())[0]
        merged = merge_lora(tuned)
        after = merged(ids())[0]
    assert not any(isinstance(m, LoRALinear) for m in merged.modules())
    torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-5)


def test_saved_factors_load_into_a_fresh_model():
    base, tuned = tiny_pair()
    perturb(tuned)
    state = lora_state(tuned)
    reloaded = load_lora(copy.deepcopy(base), state, RANK, ALPHA)
    with torch.no_grad():
        assert torch.equal(tuned(ids())[0], reloaded(ids())[0])


def test_lora_leaves_the_embeddings_unchanged():
    base, tuned = tiny_pair()
    perturb(tuned)
    with torch.no_grad():
        assert torch.equal(base.residual_stream(ids())[0], tuned.residual_stream(ids())[0])
        assert not torch.equal(base.residual_stream(ids())[1], tuned.residual_stream(ids())[1])
