"""Train a small character-level GPT on Tiny Shakespeare.

The model is model.py with 4 layers, 4 heads and a 128-wide residual stream
(about 0.8M parameters), trained for 2,000 steps on 64-character windows. On a
laptop CPU this takes a few minutes. The script saves the loss curve, the final
loss on the full training and validation text, and a sample of generated text.

Run from the repository root, after prepare.py:

    uv run python 01_build_gpt/train.py
"""

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from lab.download import sha256
from lab.plots import ACCENT, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result
from model import GPT, GPTConfig
from prepare import DATA_FILE, SHA256

SEED = 0
BLOCK_SIZE = 64  # characters of context
BATCH_SIZE = 12
N_LAYER, N_HEAD, N_EMBD = 4, 4, 128
MAX_STEPS = 2_000
LR, MIN_LR, WARMUP_STEPS = 1e-3, 1e-4, 100  # linear warm-up, then cosine decay to MIN_LR
WEIGHT_DECAY = 0.1  # on weight matrices and embeddings only
GRAD_CLIP = 1.0
EVAL_EVERY, EVAL_BATCHES = 100, 50  # the curve reuses the same 50 batches at every evaluation
VAL_FRACTION = 0.1  # the last 10% of the text is held out
TARGET_VAL_LOSS = 2.0
SAMPLE_CHARS = 500
FIGURES = Path(__file__).resolve().parent / "figures"


def build_vocab(text):
    """The sorted distinct characters, and a map from character to id."""
    chars = sorted(set(text))
    return chars, {c: i for i, c in enumerate(chars)}


def encode(text, stoi):
    return torch.tensor([stoi[c] for c in text], dtype=torch.long)


def decode(ids, chars):
    return "".join(chars[i] for i in ids)


def get_batch(data, generator, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
    """Random windows x and the same windows one character later, y. Both (batch_size, block_size)."""
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])
    return x, y


def lr_at(step):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def make_optimizer(model):
    """AdamW with weight decay on matrices and embeddings, none on biases and LayerNorm."""
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": WEIGHT_DECAY},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.99))


@torch.no_grad()
def mean_loss(model, batches):
    model.eval()
    loss = sum(model(x, y)[1].item() for x, y in batches) / len(batches)
    model.train()
    return loss


@torch.no_grad()
def full_loss(model, data, block_size=BLOCK_SIZE, batch_size=256):
    """Mean cross-entropy per character over every non-overlapping window of data."""
    model.eval()
    n = (len(data) - 1) // block_size
    x = data[: n * block_size].view(n, block_size)
    y = data[1 : n * block_size + 1].view(n, block_size)
    total = sum(model(x[i : i + batch_size], y[i : i + batch_size])[1].item() * len(x[i : i + batch_size])
                for i in range(0, n, batch_size))
    model.train()
    return total / n


def train(model, train_data, val_data):
    """Train model in place. Returns the loss curve as a list of (step, train loss, val loss)."""
    g_train = torch.Generator().manual_seed(SEED)
    g_eval = torch.Generator().manual_seed(SEED + 1)
    eval_train = [get_batch(train_data, g_eval) for _ in range(EVAL_BATCHES)]
    eval_val = [get_batch(val_data, g_eval) for _ in range(EVAL_BATCHES)]
    optimizer = make_optimizer(model)
    curve = []
    for step in range(MAX_STEPS + 1):
        if step % EVAL_EVERY == 0:
            curve.append((step, mean_loss(model, eval_train), mean_loss(model, eval_val)))
            print(f"step {step:5d}   train {curve[-1][1]:.3f}   val {curve[-1][2]:.3f}")
        if step == MAX_STEPS:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        x, y = get_batch(train_data, g_train)
        _, loss, _ = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
    return curve


def plot_loss(curve, vocab_size, final_val, path):
    steps, train_loss, val_loss = zip(*curve)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(steps, train_loss, color=NEUTRAL, linewidth=2, label="training text")
    ax.plot(steps, val_loss, color=ACCENT, linewidth=2, label="held-out text")
    uniform = math.log(vocab_size)
    ax.axhline(uniform, color=INK_2, linewidth=1)
    ax.text(steps[-1], uniform, f"uniform guess over {vocab_size} characters: {uniform:.2f}", ha="right",
            va="bottom", color=INK_2, fontsize=8.5)
    ax.axhline(TARGET_VAL_LOSS, color=INK_2, linewidth=1)
    ax.text(steps[0], TARGET_VAL_LOSS, f" target {TARGET_VAL_LOSS:.1f}", ha="left", va="top", color=INK_2,
            fontsize=8.5)
    ax.set_xlabel("training step", color=INK_2, fontsize=9)
    ax.set_ylabel("cross-entropy (nats per character)", color=INK_2, fontsize=9)
    ax.set_ylim(0, uniform * 1.12)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    style_axes(ax)
    ax.set_title(f"Stage 1: a 4-layer GPT learns Tiny Shakespeare (held-out loss {final_val:.2f})",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


def main():
    if not DATA_FILE.exists() or sha256(DATA_FILE) != SHA256:
        raise SystemExit("Tiny Shakespeare is missing or changed. Run 01_build_gpt/prepare.py first.")
    text = DATA_FILE.read_text(encoding="utf-8")
    chars, stoi = build_vocab(text)
    data = encode(text, stoi)
    n_val = int(len(data) * VAL_FRACTION)
    train_data, val_data = data[:-n_val], data[-n_val:]

    torch.manual_seed(SEED)  # the initial weights
    cfg = GPTConfig(vocab_size=len(chars), block_size=BLOCK_SIZE, n_layer=N_LAYER, n_head=N_HEAD, n_embd=N_EMBD)
    model = GPT(cfg)
    print(f"{model.num_params():,} parameters; {len(train_data):,} training and "
          f"{len(val_data):,} held-out characters\n")

    start = time.perf_counter()
    curve = train(model, train_data, val_data)
    minutes = (time.perf_counter() - start) / 60
    final_train, final_val = full_loss(model, train_data), full_loss(model, val_data)
    start_ids = torch.tensor([[stoi["\n"]]])
    sample_ids = model.generate(start_ids, SAMPLE_CHARS, generator=torch.Generator().manual_seed(SEED))
    sample = decode(sample_ids[0, 1:].tolist(), chars)

    values = {
        "config": {"block_size": BLOCK_SIZE, "batch_size": BATCH_SIZE, "n_layer": N_LAYER, "n_head": N_HEAD,
                   "n_embd": N_EMBD, "max_steps": MAX_STEPS, "lr": LR, "min_lr": MIN_LR,
                   "warmup_steps": WARMUP_STEPS, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
        "data_sha256": SHA256,
        "vocab_size": len(chars),
        "n_params": model.num_params(),
        "curve": [{"step": s, "train": t, "val": v} for s, t, v in curve],
        "final_train_loss": final_train,
        "final_val_loss": final_val,
        "minutes": minutes,
        "sample": sample,
    }
    path = save_result("01_build_gpt", "train_char", values, seed=SEED)
    plot_loss(curve, len(chars), final_val, FIGURES / "loss.png")
    print(f"\nfull-text loss: training {final_train:.3f}, held-out {final_val:.3f} "
          f"(target below {TARGET_VAL_LOSS}); {minutes:.1f} minutes")
    print(f"\nsample:\n{sample}\n")
    print(f"saved {path} and {FIGURES / 'loss.png'}")


if __name__ == "__main__":
    main()
