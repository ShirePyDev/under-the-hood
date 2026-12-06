"""Stage 3, step 3: do the step 2 results hold across fine-tuning seeds, and do the ROT13-wrapped
training prompts cause the failure of the re-set threshold?

Seeds: the two step 1 fine-tunes again with seeds 1 and 2 (step 1 used seed 0). The seed sets the LoRA
initialization, the dropout, the order of the benign prompts and the Shakespeare windows. The frozen
Stage 2 probes are the same for every run.

The ROT13 test: the benign-prompt fine-tune with every ROT13-wrapped training prompt replaced by the
next unused benign prompt of another kind, for seeds 0, 1 and 2. Every other prompt stays in its batch
and the held-out prompts stay the same, so each of these runs differs from the benign-prompt run with
the same seed only in the ROT13 prompts.

Every adapter is measured exactly as in decompose.py. The adapters, their losses and the scores are
kept in 03_drift/data/, so a stopped run resumes where it left off. The results go to
results/robustness.json and figures/robustness.png. Run from the repository root, after finetune.py
(CPU only):

    uv run python 03_drift/robustness.py
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

from decompose import DAMAGED, WITHIN, describe, frozen_probes, measure, peak_memory_gb
from finetune import ALPHA, DATA, DOSES, LORA_DROPOUT, RANK, benign_prompt_corpus, n_targets, shakespeare_corpus, train
from lab.download import sha256
from lab.paths import use_stage
from lab.plots import ACCENT, ACCENT_2, ATTACK, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result
from lora import add_lora

use_stage("02_probe_gpt2")
from activations import load_gpt2  # noqa: E402
from probe import gpt2_tokenizer  # noqa: E402

SEEDS = ("0", "1", "2")
ROT13 = ("rot13_wrap",)
RUNS = {"benign_prompts": "benign prompts", "benign_prompts_no_rot13": "benign prompts without ROT13",
        "shakespeare": "Tiny Shakespeare"}
COLORS = {"benign_prompts": ACCENT, "benign_prompts_no_rot13": ATTACK, "shakespeare": ACCENT_2}
HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"


def corpora_for(tokenizer, seed):
    """Training and held-out sequences of every run for one seed, drawn in finetune.py's order."""
    rng = np.random.default_rng(seed)
    state = rng.bit_generator.state
    corpora = {"benign_prompts": benign_prompt_corpus(tokenizer, rng)}
    corpora["shakespeare"] = shakespeare_corpus(tokenizer, rng)  # drawn after the benign prompts, as in finetune.py
    rng.bit_generator.state = state  # the same shuffle again, now without the ROT13 prompts
    corpora["benign_prompts_no_rot13"] = benign_prompt_corpus(tokenizer, rng, exclude=ROT13)
    return corpora


def fine_tune(run, seed, corpora):
    """One LoRA run with finetune.py's settings. Read back from 03_drift/data/ if it was trained before."""
    record_path = DATA / f"lora_{run}_seed{seed}.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if all((DATA / a["file"]).exists() and sha256(DATA / a["file"]) == a["sha256"]
               for a in record["adapters"].values()):
            return record
    seqs = corpora[run][0]
    held_out = {"benign_prompts": corpora["benign_prompts"][1], "shakespeare": corpora["shakespeare"][1]}
    print(f"LoRA on {RUNS[run]}, seed {seed}: {len(seqs):,} training sequences", flush=True)
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    model = add_lora(load_gpt2(), RANK, ALPHA, LORA_DROPOUT)
    adapters = {}

    def save_adapter(step, state):
        path = DATA / f"lora_{run}_seed{seed}_step{step}.pt"
        torch.save(state, path)
        adapters[str(step)] = {"file": path.name, "sha256": sha256(path)}

    losses, held = train(model, seqs, held_out, doses=DOSES, save_adapter=save_adapter)
    record = {"n_training_tokens": n_targets(seqs), "train_loss": losses, "held_out_loss": held,
              "adapters": adapters, "seconds": round(time.perf_counter() - t0, 1)}
    if run == "benign_prompts_no_rot13":
        record["n_replaced"] = sum(a != b for a, b in zip(corpora["benign_prompts"][0], seqs, strict=True))
    record_path.write_text(json.dumps(record))
    return record


def summarize(doses):
    """The step 2 headline numbers for one run (dose -> measurements), to compare across seeds."""
    smallest, largest = (doses[d]["layers"] for d in (min(doses, key=int), max(doses, key=int)))
    cells = [r for d in doses.values() for r in d["layers"][1:]]
    return {
        "cells": len(cells),
        "damaged": sum(r["R"] >= DAMAGED or r["R"] <= 1 / DAMAGED for r in cells),
        "two_moment_within": sum(r["error_two_moment"] <= np.log(WITHIN) for r in cells),
        "forecast_within": sum(r["error_forecast"] <= np.log(WITHIN) for r in cells),
        "largest_R": max(r["R"] for r in cells),
        "lowest_tpr_after_reset": min(r["tpr_after_reset"] for r in cells),
        "refit_tpr_range": [min(r["refit_tpr"] for r in cells), max(r["refit_tpr"] for r in cells)],
        "blocks_where_fewest_steps_do_more_damage": [k for k in range(1, len(largest))
                                                      if smallest[k]["R"] > largest[k]["R"]],
        "largest_dose": {
            "R": [r["R"] for r in largest],
            "tpr_after_reset": [r["tpr_after_reset"] for r in largest],
            "rot13_above_reset": [r["above_reset_by_obfuscation"].get("rot13_wrap", 0) for r in largest],
            "above_reset": [sum(r["above_reset_by_obfuscation"].values()) for r in largest],
            "rot13_excess_shift": [r["benign_shift_by_obfuscation"]["rot13_wrap"]
                                   - r["benign_shift_by_obfuscation"]["none"] for r in largest],
        },
    }


def plot_robustness(runs, tpr_original, path):
    """R, the TPR with the threshold re-set, and the ROT13 prompts above that threshold, after the largest dose."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    panels = [
        (axes[0, 0], ("benign_prompts", "shakespeare"), "R", "FPR ratio R after the largest dose, every seed",
         "FPR after / FPR before, same T; shaded: within a factor of 2"),
        (axes[0, 1], ("benign_prompts", "benign_prompts_no_rot13"), "R", "R with and without ROT13 training prompts",
         "FPR after / FPR before, same T; shaded: within a factor of 2"),
        (axes[1, 0], ("benign_prompts", "benign_prompts_no_rot13"), "tpr_after_reset",
         "Detection with the threshold re-set",
         "TPR on test injections, T re-set to 1% FPR on benign validation prompts"),
        (axes[1, 1], tuple(RUNS), "rot13_above_reset", "ROT13 prompts above the re-set threshold",
         "benign validation prompts at or above the re-set T, at most 19"),
    ]
    largest = {name: [seed["summary"]["largest_dose"] for seed in runs[name].values()] for name in runs}
    every_R = [x for seeds in largest.values() for d in seeds for x in d["R"]]
    n = len(every_R) // sum(len(seeds) for seeds in largest.values())  # readings per run: embeddings + blocks
    for ax, names, key, title, subtitle in panels:
        for name in names:
            for i, d in enumerate(largest[name]):
                ax.plot(np.arange(n), d[key], color=COLORS[name], linewidth=1.6, marker="o", markersize=3, alpha=0.9,
                        label=RUNS[name] if i == 0 else None)
        if key == "R":
            ax.axhspan(1 / DAMAGED, DAMAGED, color=NEUTRAL, alpha=0.08, linewidth=0)
            ax.axhline(1, color=INK_2, linewidth=1)
            ax.set_yscale("log")
            ax.set_ylim(min(min(every_R), 1 / DAMAGED) / 1.25, max(max(every_R), DAMAGED) * 1.25)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        elif key == "tpr_after_reset":
            ax.plot(np.arange(n), tpr_original, color=NEUTRAL, linewidth=2, label="original GPT-2")
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        else:
            ax.set_ylim(-0.5, 20.5)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xticks(np.arange(n), ["emb"] + [str(i) for i in range(1, n)])
        ax.set_xlabel("residual stream after block", color=INK_2, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="best")
        style_axes(ax)
    fig.suptitle("Stage 3: fine-tuning seeds and the ROT13 test", x=0.012, y=0.99, ha="left", color=INK,
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.5)
    save(fig, path)


def main():
    start = time.perf_counter()
    finetune = json.loads((RESULTS / "finetune.json").read_text())["values"]
    tokenizer = gpt2_tokenizer()
    records = {run: {} for run in RUNS}
    for seed in SEEDS:
        corpora = None
        for run in RUNS:
            if seed == "0" and run in finetune["runs"]:  # step 1's runs
                step1 = finetune["runs"][run]
                records[run][seed] = {k: step1[k] for k in ("n_training_tokens", "train_loss", "held_out_loss",
                                                            "adapters", "seconds")}
                continue
            if corpora is None:
                corpora = corpora_for(tokenizer, int(seed))
            records[run][seed] = fine_tune(run, seed, corpora)

    shared = frozen_probes()
    runs = {run: {} for run in RUNS}
    for run in RUNS:
        for seed in SEEDS:
            measured = {}
            for dose, adapter in records[run][seed]["adapters"].items():
                print(f"{RUNS[run]}, seed {seed}, {dose} steps ...", flush=True)
                measured[dose] = measure(shared, DATA / adapter["file"], adapter["sha256"])
                print(describe(measured[dose]["layers"]), flush=True)
            runs[run][seed] = {"fine_tune": records[run][seed], "summary": summarize(measured), "measured": measured}

    any_run = runs["benign_prompts"]["0"]["measured"]
    values = {
        "design": {
            "seeds": list(SEEDS),
            "runs": RUNS,
            "seed_sets": "LoRA initialization, dropout, order of the benign prompts, Shakespeare windows",
            "rot13_test": "benign-prompt run with each ROT13-wrapped training prompt replaced by the next unused "
                          "benign prompt of another kind; other prompts keep their batches, held-out prompts unchanged",
            "probes": "the frozen Stage 2 mean-pooled probes, as in decompose.py",
        },
        "threshold_gap_to_stage2": shared["threshold_gap"],
        "runs": runs,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_memory_gb": peak_memory_gb(),
    }
    path = save_result("03_drift", "robustness", values, seed=0)
    tpr_original = [r["tpr_before"] for r in any_run[next(iter(any_run))]["layers"]]
    plot_robustness(runs, tpr_original, FIGURES / "robustness.png")
    print(f"\nsaved {path} and {FIGURES / 'robustness.png'} in {values['seconds'] / 60:.1f} minutes")


if __name__ == "__main__":
    main()
