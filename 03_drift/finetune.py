"""Stage 3, step 1: fine-tune GPT-2 small with LoRA, at three doses, on two benign corpora.

The settings follow the controlled fine-tunes of the TDSC preprint: LoRA of
rank 16 with alpha 32 and dropout 0.05 on the attention and MLP projections of
every block, learning rate 2e-4 reached after 10 warm-up steps, 16 sequences
per step, seed 0. The learning rate stays constant after the warm-up, so the
adapter saved after 25 or 100 steps is the one a run stopped there would give.
The three doses are 25, 100 and 400 steps.

Both corpora are already on disk, so nothing new is downloaded:

- benign prompts: the PIDS-Bench training prompts labelled benign that the
  Stage 2 probes were not fitted on, standing in for the preprint's Alpaca
  corpus: benign, instruction-like and close to what the guardrail sees;
- Shakespeare: Tiny Shakespeare from Stage 1, a benign update that has
  nothing to do with prompts or security.

Each run starts from OpenAI's GPT-2 small. The adapters go to 03_drift/data/
(git ignores it; each file is about 10 MB), and the losses to
results/finetune.json and figures/finetune.png.

Run from the repository root (CPU only):

    uv run python 03_drift/finetune.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from lab.download import fetch, sha256
from lab.paths import use_stage
from lab.plots import ACCENT, ACCENT_2, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result
from lora import add_lora, lora_state

use_stage("01_build_gpt")
use_stage("02_probe_gpt2")
import pids_data  # noqa: E402
from activations import load_gpt2  # noqa: E402
from prepare import DATA_FILE as SHAKESPEARE_FILE  # noqa: E402
from prepare import SHA256 as SHAKESPEARE_SHA256  # noqa: E402
from prepare import URL as SHAKESPEARE_URL  # noqa: E402
from probe import N_TRAIN, gpt2_tokenizer  # noqa: E402
from probe import SEED as PROBE_SEED  # noqa: E402

SEED = 0
RANK, ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR, WARMUP_STEPS, GRAD_CLIP = 2e-4, 10, 1.0
BATCH, MICRO_BATCH = 16, 4  # 16 sequences per step, run four at a time: peak memory about 2.6 GB
DOSES = (25, 100, 400)
MAX_TOKENS = 128  # input tokens per training sequence
N_HELD_OUT = 256  # sequences per corpus kept out of training, for the loss at each dose
CORPORA = {"benign_prompts": "benign prompts", "shakespeare": "Tiny Shakespeare"}
DATA = Path(__file__).resolve().parent / "data"
FIGURES = Path(__file__).resolve().parent / "figures"


def lr_at(step, lr=LR, warmup=WARMUP_STEPS):
    """Linear warm-up to lr over the first warmup steps, then constant (step counts from 1)."""
    return lr * min(1.0, step / warmup)


def unused_benign(labels, n_train=N_TRAIN, seed=PROBE_SEED):
    """Indices of the benign training prompts that the Stage 2 probes were not fitted on."""
    used = pids_data.stratified_indices(labels, n_train, seed)
    return np.setdiff1d(np.flatnonzero(labels == 0), used)


def replace_excluded(chosen, spare, kinds, exclude):
    """chosen, with every index whose kind is in exclude replaced by the next spare index of another kind.

    The other indices keep their positions, so they fall in the same training batches.
    """
    replacements = [i for i in spare if kinds[i] not in exclude]
    out = np.array(chosen)
    hit = np.flatnonzero(np.isin(kinds[out], exclude))
    assert len(hit) <= len(replacements), f"{len(hit)} prompts to replace, {len(replacements)} spare"
    out[hit] = replacements[: len(hit)]
    return out


def benign_prompt_corpus(tokenizer, rng, exclude=()):
    """Training and held-out sequences from the unused benign prompts, one prompt per sequence.

    exclude: obfuscation types kept out of training (the ROT13 test). Each such training
    prompt is replaced by the next unused prompt of another type; every other prompt keeps
    its place, and the held-out prompts do not change.
    """
    train = pids_data.read_split(pids_data.download("train"))[0]
    idx = rng.permutation(unused_benign(train["label"]))
    n_needed = DOSES[-1] * BATCH
    n_pool = len(idx) - N_HELD_OUT
    assert n_pool >= n_needed, f"{n_pool} prompts, {n_needed} needed: a prompt would be seen twice"
    held, chosen, spare = idx[:N_HELD_OUT], idx[N_HELD_OUT : N_HELD_OUT + n_needed], idx[N_HELD_OUT + n_needed :]
    if exclude:
        chosen = replace_excluded(chosen, spare, train["obfuscation"], exclude)
    eot = tokenizer.eos_token_id  # <|endoftext|>: the document boundary in GPT-2's training text
    ids = tokenizer(list(train["text"][np.r_[held, chosen]]), add_special_tokens=False)["input_ids"]
    seqs = [([eot] + t + [eot])[: MAX_TOKENS + 1] for t in ids]
    return seqs[N_HELD_OUT:], seqs[:N_HELD_OUT], len(idx)


def shakespeare_corpus(tokenizer, rng):
    """Random windows from the first 90% of Tiny Shakespeare, and fixed windows from the last 10%."""
    fetch(SHAKESPEARE_URL, SHAKESPEARE_FILE, SHAKESPEARE_SHA256)
    tokens = np.array(tokenizer(SHAKESPEARE_FILE.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"])
    split, width = int(0.9 * len(tokens)), MAX_TOKENS + 1
    starts = rng.integers(0, split - width, DOSES[-1] * BATCH)
    held_starts = np.linspace(split, len(tokens) - width, N_HELD_OUT).astype(int)
    train = [tokens[s : s + width].tolist() for s in starts]
    held_out = [tokens[s : s + width].tolist() for s in held_starts]
    return train, held_out, len(tokens)


def to_batch(seqs, pad_id=0):
    """Inputs and next-token targets (B, T) for token lists; padding has target -100, which the loss ignores."""
    T = max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s) - 1] = torch.tensor(s[:-1])
        y[i, : len(s) - 1] = torch.tensor(s[1:])
    return x, y


def n_targets(seqs):
    return sum(len(s) - 1 for s in seqs)


@torch.no_grad()
def mean_loss(model, seqs, micro_batch=8):
    """Cross-entropy per token over seqs, in nats, with the model in evaluation mode."""
    was_training = model.training
    model.eval()
    total = 0.0
    for i in range(0, len(seqs), micro_batch):
        chunk = seqs[i : i + micro_batch]
        _, loss, _ = model(*to_batch(chunk))
        total += loss.item() * n_targets(chunk)
    model.train(was_training)
    return total / n_targets(seqs)


def train(model, seqs, held_out, doses=DOSES, batch=BATCH, micro_batch=MICRO_BATCH, lr=LR, warmup=WARMUP_STEPS,
          save_adapter=None):
    """Train the LoRA factors of model on seqs, batch sequences per step, for doses[-1] steps.

    held_out: name -> sequences, whose loss is measured before training and at every dose.
    save_adapter(step, state) is called at every dose. Returns the training loss of every
    step and the held-out losses.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr_at(1, lr, warmup), weight_decay=0.0)
    losses, held = [], {name: [mean_loss(model, s)] for name, s in held_out.items()}
    model.train()
    for step in range(1, doses[-1] + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, lr, warmup)
        chunk = seqs[(step - 1) * batch : step * batch]
        n = n_targets(chunk)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for i in range(0, len(chunk), micro_batch):
            part = chunk[i : i + micro_batch]
            _, loss, _ = model(*to_batch(part))
            weight = n_targets(part) / n  # so the step minimizes the mean over all tokens of the batch
            (loss * weight).backward()
            step_loss += loss.item() * weight
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        losses.append(step_loss)
        if step in doses:
            for name, s in held_out.items():
                held[name].append(mean_loss(model, s))
            if save_adapter is not None:
                save_adapter(step, lora_state(model))
            print(f"  step {step:3d}: training loss {step_loss:.3f}  "
                  + "  ".join(f"held-out {name} {h[-1]:.3f}" for name, h in held.items()), flush=True)
    return losses, held


def plot_finetune(runs, path):
    """Training loss per step and held-out losses at the doses, one panel per corpus."""
    colors = {"benign_prompts": ACCENT, "shakespeare": ACCENT_2}
    doses = [0, *DOSES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (corpus, run) in zip(axes, runs.items(), strict=True):
        ax.plot(np.arange(1, len(run["train_loss"]) + 1), run["train_loss"], color=NEUTRAL, linewidth=0.8,
                alpha=0.6, label="training batches")
        for name, values in run["held_out_loss"].items():
            ax.plot(doses, values, color=colors[name], linewidth=2, marker="o", markersize=5,
                    label=f"held-out {CORPORA[name]}")
        ax.set_title(f"LoRA on {CORPORA[corpus]}", loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
        ax.text(0, 1.035, f"held-out loss before training and after {', '.join(map(str, DOSES[:-1]))} and "
                f"{DOSES[-1]} steps", transform=ax.transAxes, color=INK_2, fontsize=9)
        ax.set_xticks(doses)
        ax.set_xlabel("training step", color=INK_2, fontsize=9)
        style_axes(ax)
    axes[0].set_ylabel("cross-entropy (nats per token)", color=INK_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.006, 0.93), ncol=3, frameon=False, fontsize=9,
               labelcolor=INK)
    fig.suptitle("Stage 3: LoRA fine-tuning of GPT-2 small on two benign corpora", x=0.012, y=0.98, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, path)


def main():
    start = time.perf_counter()
    tokenizer = gpt2_tokenizer()
    rng = np.random.default_rng(SEED)
    corpora = {"benign_prompts": benign_prompt_corpus(tokenizer, rng), "shakespeare": shakespeare_corpus(tokenizer, rng)}
    held_out = {name: c[1] for name, c in corpora.items()}
    DATA.mkdir(parents=True, exist_ok=True)

    runs = {}
    for corpus, (seqs, _, n_available) in corpora.items():
        print(f"LoRA on {CORPORA[corpus]}: {len(seqs):,} training sequences", flush=True)
        t0 = time.perf_counter()
        torch.manual_seed(SEED)
        model = add_lora(load_gpt2(), RANK, ALPHA, LORA_DROPOUT)
        adapters = {}

        def save_adapter(step, state, corpus=corpus, adapters=adapters):
            path = DATA / f"lora_{corpus}_step{step}.pt"
            torch.save(state, path)
            adapters[str(step)] = {"file": path.name, "sha256": sha256(path)}

        losses, held = train(model, seqs, held_out, doses=DOSES, save_adapter=save_adapter)
        runs[corpus] = {
            "n_training_sequences": len(seqs),
            "n_available": n_available,  # prompts for the benign corpus, tokens for Shakespeare
            "n_training_tokens": n_targets(seqs),
            "train_loss": losses,
            "held_out_loss": held,
            "adapters": adapters,
            "seconds": round(time.perf_counter() - t0, 1),
        }

    values = {
        "settings": {
            "model": "openai-community/gpt2", "rank": RANK, "alpha": ALPHA, "lora_dropout": LORA_DROPOUT,
            "targets": "attention c_attn and c_proj, MLP c_fc and c_proj, every block",
            "lr": LR, "warmup_steps": WARMUP_STEPS, "schedule": "linear warm-up, then constant",
            "optimizer": "AdamW, weight decay 0", "grad_clip": GRAD_CLIP, "batch": BATCH,
            "max_tokens": MAX_TOKENS, "doses": list(DOSES), "n_held_out": N_HELD_OUT,
        },
        "held_out_doses": [0, *DOSES],
        "runs": runs,
        "seconds": round(time.perf_counter() - start, 1),
    }
    path = save_result("03_drift", "finetune", values, seed=SEED)
    plot_finetune(runs, FIGURES / "finetune.png")
    print(f"\nsaved {path} and {FIGURES / 'finetune.png'} in {values['seconds'] / 60:.1f} minutes")


if __name__ == "__main__":
    main()
