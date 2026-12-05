"""Tests for logit_lens.py, on a small model with random weights (no download)."""

import torch

from logit_lens import first_layer_on_top, lens_probs, plot_lens, show
from model import GPT, GPTConfig

TINY = GPTConfig(vocab_size=50, block_size=16, n_layer=3, n_head=2, n_embd=32)


def test_lens_shapes_and_last_row_is_the_model_output():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    ids = torch.randint(0, TINY.vocab_size, (1, 7), generator=torch.Generator().manual_seed(0))
    probs = lens_probs(model, ids)
    assert probs.shape == (TINY.n_layer + 1, 7, TINY.vocab_size)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(TINY.n_layer + 1, 7))
    with torch.no_grad():
        logits, _, _ = model(ids)
    assert torch.allclose(probs[-1], torch.softmax(logits[0], dim=-1), atol=1e-6)


def test_first_layer_on_top():
    probs = torch.zeros(4, 1, 3)
    probs[:, 0] = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.4, 0.1], [0.1, 0.8, 0.1]])
    assert first_layer_on_top(probs, 1) == 1
    assert first_layer_on_top(probs, 2) is None


def test_show_makes_tokens_printable():
    assert show(" Friday") == "Friday"
    assert show("\n") == "↵"
    assert show(" ") == "␣"
    assert show(" extraordinarily") == "extraord…"


def test_plot_writes_a_figure(tmp_path):
    probs = torch.softmax(torch.randn(4, 5, 10, generator=torch.Generator().manual_seed(0)), dim=-1)
    path = tmp_path / "lens.png"
    plot_lens(probs, [f"t{i}" for i in range(5)], lambda i: f" w{i}", path)
    assert path.exists() and path.stat().st_size > 0
