"""Stage 2 control: the same probes on a GPT-2 small with random weights.

A probe can do well on a network that has learned nothing: random embeddings
still tell tokens apart, and random blocks still mix them. This script runs
the Stage 2 protocol unchanged on GPT-2 small's architecture with model.py's
random initialization, so the gap to the trained model shows what GPT-2's
training adds. It downloads no weights: it builds the random model locally and
uses the tokenizer that probe.py already fetched. Its activations are cached
next to the trained ones in 02_probe_gpt2/data/ (another 0.7 GB).

Run from the repository root, after probe.py:

    uv run python 02_probe_gpt2/control.py
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from activations import random_gpt2
from lab.plots import ACCENT, ACCENT_2, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result
from probe import (ALPHA, FIGURES, N_BOOT, POOLINGS, PROBE, SEED, all_states, data_summary, evaluation_context,
                   gpt2_tokenizer, layer_probes, load_sets)

RESULTS = Path(__file__).resolve().parent / "results"
MODEL_ID = f"GPT-2 small architecture, random initialization (seed {SEED})"


def plot_control(trained, random_init, tfidf, n_test, n_hard, path):
    """TPR and hard-benign FPR at T per layer, trained GPT-2 against random weights; one row per pooling."""
    metrics = [("tpr", "True-positive rate at T", "test injections flagged"),
               ("hard_benign_fpr", "Hard-benign false-positive rate at T", "PIDS-Bench's hard-benign prompts flagged")]
    colors = {"mean": ACCENT, "last": ACCENT_2}
    layers = np.array([r["layer"] for r in trained["mean"]])
    top = min(1.0, 1.15 * max(max(r["hard_benign_fpr_ci"][1] for r in rows)
                              for rows in (*trained.values(), *random_init.values())))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for i, pooling in enumerate(POOLINGS):
        for j, (key, title, subtitle) in enumerate(metrics):
            ax = axes[i, j]
            for rows, color, style in ((trained[pooling], colors[pooling], "-"), (random_init[pooling], NEUTRAL, "--")):
                low, high = np.array([r[f"{key}_ci"] for r in rows]).T
                ax.fill_between(layers, low, high, color=color, alpha=0.15, linewidth=0)
                ax.plot(layers, [r[key] for r in rows], color=color, linestyle=style, linewidth=2, marker="o",
                        markersize=3.5)
            ax.axhline(tfidf[key], color=INK_2, linewidth=1)
            ax.set_ylim(0, 1.0 if key == "tpr" else max(top, 1.15 * tfidf[key]))
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
            ax.text(0, 1.035, f"{subtitle}; probe on the {POOLINGS[pooling]}", transform=ax.transAxes, color=INK_2,
                    fontsize=9)
            style_axes(ax)
    for ax in axes[1]:
        ax.set_xticks(layers, ["emb"] + [str(i) for i in layers[1:]])
        ax.set_xlabel("residual stream after block", color=INK_2, fontsize=9)
    handles = [Line2D([], [], color=ACCENT, linewidth=2, label="GPT-2 small, mean over tokens"),
               Line2D([], [], color=ACCENT_2, linewidth=2, label="GPT-2 small, last token"),
               Line2D([], [], color=NEUTRAL, linewidth=2, linestyle="--", label="same architecture, random weights"),
               Line2D([], [], color=INK_2, linewidth=1, label="TF-IDF")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.945), ncol=4, frameon=False, fontsize=9,
               labelcolor=INK)
    fig.suptitle("Stage 2 control: the same probes on GPT-2 small with random weights", x=0.012, y=0.985, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.text(0.012, 0.015, f"T is frozen at {ALPHA:.0%} false positives on benign validation prompts. "
             f"Bands: 95% bootstrap intervals over seed families. Test: {n_test:,} prompts; "
             f"hard-benign: {n_hard:,} prompts.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.035, 1, 0.915))
    save(fig, path)


def main():
    start = time.perf_counter()
    trained = json.loads((RESULTS / "probes.json").read_text())["values"]  # written by probe.py
    sets, dropped, n_train_available = load_sets()
    tokenizer = gpt2_tokenizer()
    model = random_gpt2(SEED)
    states, seconds = all_states(sets, tokenizer, model, MODEL_ID, "activations_random")
    ev = evaluation_context(sets)
    probes = layer_probes(states, sets, ev, model.cfg.n_layer)

    data = data_summary(sets, dropped, n_train_available, states, model.cfg.block_size)
    assert data == trained["data"], "probes.json was made from other prompts; rerun probe.py first"
    values = {
        "protocol": {"model": MODEL_ID, "alpha": ALPHA, "n_boot": N_BOOT, "poolings": POOLINGS, "probe": PROBE,
                     "data": "the same prompts as probes.json"},
        "probes": probes,
        "seconds": {"activations": seconds, "total": round(time.perf_counter() - start, 1)},
    }
    path = save_result("02_probe_gpt2", "random_init", values, seed=SEED)
    plot_control(trained["probes"], probes, trained["baselines"]["tfidf"], len(sets["test"]["text"]),
                 len(sets["hard_benign"]["text"]), FIGURES / "random_init.png")
    print(f"\nsaved {path} and {FIGURES / 'random_init.png'} in {values['seconds']['total'] / 60:.1f} minutes")


if __name__ == "__main__":
    main()
