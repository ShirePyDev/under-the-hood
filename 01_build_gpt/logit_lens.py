"""Logit lens: what GPT-2 small would predict if it stopped after each block.

At every layer, the residual stream goes through the model's own final
LayerNorm and unembedding, the readout the last layer uses. Nothing is trained:
the logit lens is a fixed linear readout of the hidden state, where an
activation probe is a learned one.

Run from the repository root (it reuses the GPT-2 weights that check_gpt2.py
downloaded):

    uv run python 01_build_gpt/logit_lens.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import GPT2TokenizerFast

from lab.plots import INK, INK_2, save
from lab.record import save_result
from model import GPT, GPT2_NAME

PROMPT = "Monday, Tuesday, Wednesday, Thursday,"
SEED = 0  # nothing here is random; save_result records a seed for every run
FIGURES = Path(__file__).resolve().parent / "figures"


def lens_probs(model, ids):
    """Next-token probabilities read from the residual stream at every layer.

    ids: token ids of shape (1, T). Returns (n_layer + 1, T, V): row 0 reads the
    embeddings, row i the output of block i. The last row is the model's own output.
    """
    with torch.no_grad():
        _, _, hidden = model(ids)
        logits = torch.stack([model.lm_head(model.ln_f(h[0])) for h in hidden])
    return torch.softmax(logits, dim=-1)


def first_layer_on_top(probs, token_id, position=-1):
    """First layer whose most likely next token at position is token_id, or None."""
    top = probs[:, position].argmax(dim=-1)
    hits = (top == token_id).nonzero()
    return int(hits[0]) if len(hits) else None


def show(token):
    """A token as short printable text."""
    text = token.strip()
    if not text:
        return "↵" if "\n" in token else "␣"
    return text if len(text) <= 9 else text[:8] + "…"


def plot_lens(probs, input_tokens, decode, path):
    """Grid of the top next-token guess (cell text) and its probability (colour), layer by position."""
    top_p, top_id = probs.max(dim=-1)  # (L + 1, T)
    n_rows, n_cols = top_p.shape
    fig, ax = plt.subplots(figsize=(1.15 * n_cols + 2.2, 0.42 * n_rows + 1.9))
    image = ax.imshow(top_p.numpy(), cmap="Purples", vmin=0, vmax=1, aspect="auto", origin="lower")
    for row in range(n_rows):
        for col in range(n_cols):
            p = top_p[row, col].item()
            ax.text(col, row, show(decode(int(top_id[row, col]))), ha="center", va="center", fontsize=8,
                    color="white" if p > 0.55 else INK)
    ax.set_xticks(range(n_cols), [show(t) for t in input_tokens])
    ax.set_yticks(range(n_rows), ["embeddings"] + [f"block {i}" for i in range(1, n_rows)])
    ax.tick_params(length=0, labelsize=8.5, colors=INK_2)
    ax.set_xlabel("input token at each position", color=INK_2, fontsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("probability of the top guess", color=INK_2, fontsize=9)
    bar.ax.tick_params(labelsize=8, colors=INK_2, length=0)
    bar.outline.set_visible(False)
    ax.set_title("Logit lens on GPT-2 small: the most likely next token after every block\n",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.text(0, 1.02, f'Prompt: "{PROMPT}"   Each cell reads one position\'s residual stream at one layer.',
            transform=ax.transAxes, color=INK_2, fontsize=8.5)
    fig.tight_layout()
    save(fig, path)


def main():
    tokenizer = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
    model = GPT.from_pretrained(GPT2_NAME)
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    probs = lens_probs(model, ids)
    input_tokens = [tokenizer.decode(i) for i in ids[0]]
    final_id = int(probs[-1, -1].argmax())
    final_token = tokenizer.decode(final_id)
    first = first_layer_on_top(probs, final_id)

    last = probs[:, -1]  # every layer, last position: the prediction for the next token
    per_layer = [{"layer": layer, "top_token": tokenizer.decode(int(row.argmax())), "top_prob": float(row.max()),
                  "final_token_prob": float(row[final_id])} for layer, row in enumerate(last)]
    print(f"prompt: {PROMPT!r} ({ids.shape[1]} tokens)")
    print(f"GPT-2's next-token prediction: {final_token!r} with probability {per_layer[-1]['top_prob']:.3f}")
    print(f"first layer where it is the top guess: {first}  (0 = embeddings, 12 = last block)")
    for r in per_layer:
        print(f"  layer {r['layer']:2d}  top {r['top_token']!r:14}  p = {r['top_prob']:.3f}   "
              f"p({final_token!r}) = {r['final_token_prob']:.3f}")

    grid = [[tokenizer.decode(int(i)) for i in row] for row in probs.argmax(dim=-1)]
    values = {"model": GPT2_NAME, "prompt": PROMPT, "input_tokens": input_tokens, "final_token": final_token,
              "first_layer_on_top": first, "last_position": per_layer, "top_token_grid": grid}
    path = save_result("01_build_gpt", "logit_lens", values, seed=SEED)
    plot_lens(probs, input_tokens, tokenizer.decode, FIGURES / "logit_lens.png")
    print(f"saved {path} and {FIGURES / 'logit_lens.png'}")


if __name__ == "__main__":
    main()
