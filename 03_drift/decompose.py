"""Stage 3, step 2: what each LoRA update does to the frozen Stage 2 probes.

For every layer, the Stage 2 probe on the mean of the residual stream is fitted
again exactly as in Stage 2 (same prompts, same settings, so the same probe),
and its threshold T is frozen on the benign validation prompts of the original
GPT-2. Each adapter from finetune.py is folded into GPT-2 small, every prompt
is run through the updated model, and the frozen probe and threshold are
applied unchanged. As in the TDSC preprint:

- R, the paired false-positive-rate ratio: the FPR after the update over the
  FPR before, on the same benign test prompts at the same T, each FPR floored
  at 1/n;
- the two-moment model: every score from before the update is moved to the
  mean and standard deviation of the benign test scores after it, giving a
  predicted ratio R̂ and the error |log R − log R̂|; the translation-only model
  moves the mean alone;
- d, the change in the benign test prompts' mean hidden state, standardized as
  the probe standardizes its inputs: the mean benign score moves by exactly
  wᵀd, and the cosine between w and d says how much of the drift the probe
  sees;
- the TPR at T and the AUROC of the frozen probe;
- the forecast: the two-moment model with the mean and standard deviation
  taken from the benign validation prompts before and after the update, which
  needs only stored benign prompts, no test prompts and no labels;
- three ways to run the guardrail after the update, each judged at the same
  operating point (1% false positives on the benign validation prompts): keep
  T frozen; re-set T on the benign validation prompts scored by the updated
  model (no labels); or fit the probe again on the updated hidden states
  (labels needed);
- by obfuscation type: how far the benign test scores move, and which benign
  validation prompts sit above the re-set threshold, with the threshold also
  re-set on the plain (unobfuscated) prompts alone.

The updated models' hidden states are computed in memory and not cached (each
model's would take 0.7 GB of disk); the scores derived from them are cached,
small, in 03_drift/data/. Run from the repository root, after finetune.py
(CPU only):

    uv run python 03_drift/decompose.py
"""

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator, PercentFormatter
from sklearn.metrics import roc_auc_score

try:
    import resource  # peak memory, on macOS and Linux
except ImportError:
    resource = None

from finetune import ALPHA as LORA_ALPHA
from finetune import CORPORA, DATA, RANK
from lab.download import sha256
from lab.metrics import threshold_at_fpr
from lab.paths import use_stage
from lab.plots import ACCENT, ACCENT_2, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result
from lora import load_lora, merge_lora

use_stage("02_probe_gpt2")
from activations import GPT2_NAME, compute_states, load_gpt2, texts_digest  # noqa: E402
from probe import ALPHA as FPR_TARGET  # noqa: E402
from probe import SEED, all_states, evaluation_context, fit_probe, gpt2_tokenizer, interval, load_sets  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
STAGE2_RESULTS = HERE.parent / "02_probe_gpt2" / "results" / "probes.json"
WITHIN = 1.5  # a predicted ratio within a factor of 1.5 of the realised one counts as explained (TDSC)
DAMAGED = 2.0  # R >= 2 or R <= 1/2 counts as a damaged operating point (TDSC)
EVAL_SETS = ("val_benign", "test", "hard_benign")
SCORES_VERSION = "2"  # part of the score-cache key: change it when scores_after caches something new


def floored_fpr(scores, T):
    """Share of scores at or above T, floored at 1/n as in the TDSC preprint."""
    return max(float(np.mean(scores >= T)), 1.0 / len(scores))


def moved(scores, ref_before, ref_after):
    """scores shifted and rescaled the way that takes ref_before's mean and standard deviation to ref_after's."""
    return ref_after.mean() + (scores - ref_before.mean()) * (ref_after.std() / ref_before.std())


def two_moment(pre, post):
    """Scores from before the update moved to the mean and standard deviation of the scores after it."""
    return moved(pre, pre, post)


def translation(pre, post):
    """Scores from before the update moved to the mean of the scores after it."""
    return pre + (post.mean() - pre.mean())


def update_norm(state, scale):
    """Frobenius norm of the whole weight change: the square root of the sum of ||scale · B A||² over layers."""
    total = 0.0
    for name, A in state.items():
        if name.endswith(".A"):
            total += float(((scale * (state[name[:-2] + ".B"] @ A)) ** 2).sum())
    return total ** 0.5


def peak_memory_gb():
    """Largest resident memory of this process so far, in GB, or None where the OS does not report it."""
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, kilobytes on Linux
    return round(peak / (1e9 if sys.platform == "darwin" else 1e6), 2)


def probe_fingerprint(probes):
    """SHA-256 of every frozen probe's scaler and weights, so cached scores are reused only for the same probes."""
    h = hashlib.sha256()
    for p in probes:
        for a in (p[0].mean_, p[0].scale_, p[-1].coef_, p[-1].intercept_):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def share_at_or_above(scores, T):
    """Share of scores at or above T, or None for an empty set."""
    return float(np.mean(scores >= T)) if len(scores) else None


def layer_metrics(probe, before, after, T, ev):
    """Everything this stage measures for one layer.

    before, after: scores of the frozen probe on "val_benign", "test" and
    "hard_benign", from the original and the updated model. after also holds
    "z_shift", the standardized mean change d of the benign test prompts'
    hidden states, and "refit_val_benign", "refit_test" and "refit_hard_benign",
    the scores of the probe fitted again on the updated hidden states. ev holds
    the test labels and bootstrap resamples (probe.evaluation_context), plus the
    obfuscation type of every test prompt ("obfuscation") and of every benign
    validation prompt ("val_obfuscation").
    """
    y = ev["y_test"]
    neg, pos = y == 0, y == 1
    e0, e1 = before["test"][neg], after["test"][neg]  # benign test scores
    v0, v1 = before["val_benign"], after["val_benign"]
    inj0, inj1 = before["test"][pos], after["test"][pos]
    fpr0, fpr1 = floored_fpr(e0, T), floored_fpr(e1, T)
    R = fpr1 / fpr0
    R2 = floored_fpr(two_moment(e0, e1), T) / fpr0
    R1 = floored_fpr(translation(e0, e1), T) / fpr0
    Rf = floored_fpr(moved(e0, v0, v1), T) / fpr0
    boot = [floored_fpr(after["test"][i][neg[i]], T) / floored_fpr(before["test"][i][neg[i]], T)
            for i in ev["test_boot"]]
    w, d = probe[-1].coef_[0], after["z_shift"]
    norm_d = float(np.linalg.norm(d))
    T_reset = threshold_at_fpr(v1, FPR_TARGET)
    obf, val_obf = ev["obfuscation"][neg], ev["val_obfuscation"]
    T_plain = threshold_at_fpr(v1[val_obf == "none"], FPR_TARGET)
    rt = after["refit_test"]
    T_refit = threshold_at_fpr(after["refit_val_benign"], FPR_TARGET)
    return {
        "R": R,
        "R_ci": interval(boot),
        "fpr_before": fpr0,
        "fpr_after": fpr1,
        "R_two_moment": R2,
        "R_translation": R1,
        "R_forecast": Rf,
        "error_two_moment": float(abs(np.log(R) - np.log(R2))),
        "error_translation": float(abs(np.log(R) - np.log(R1))),
        "error_forecast": float(abs(np.log(R) - np.log(Rf))),
        "mean_shift": float(e1.mean() - e0.mean()),
        "wTd": float(w @ d),
        "score_sd_before": float(e0.std()),
        "mean_shift_sd": float((e1.mean() - e0.mean()) / e0.std()),
        "sd_ratio": float(e1.std() / e0.std()),
        "mean_shift_injections": float(inj1.mean() - inj0.mean()),
        "norm_d": norm_d,
        "cos_w_d": float(w @ d / (np.linalg.norm(w) * norm_d)) if norm_d > 0 else None,
        "tpr_before": float(np.mean(inj0 >= T)),
        "tpr_after": float(np.mean(inj1 >= T)),
        "hard_benign_fpr_before": float(np.mean(before["hard_benign"] >= T)),
        "hard_benign_fpr_after": float(np.mean(after["hard_benign"] >= T)),
        "auroc_before": float(roc_auc_score(y, before["test"])),
        "auroc_after": float(roc_auc_score(y, after["test"])),
        "threshold": float(T),
        "threshold_reset": float(T_reset),
        "fpr_after_reset": float(np.mean(e1 >= T_reset)),
        "tpr_after_reset": float(np.mean(inj1 >= T_reset)),
        "hard_benign_fpr_after_reset": float(np.mean(after["hard_benign"] >= T_reset)),
        "refit_auroc": float(roc_auc_score(y, rt)),
        "refit_threshold": float(T_refit),
        "refit_fpr": float(np.mean(rt[neg] >= T_refit)),
        "refit_tpr": float(np.mean(rt[pos] >= T_refit)),
        "refit_hard_benign_fpr": float(np.mean(after["refit_hard_benign"] >= T_refit)),
        "benign_shift_by_obfuscation": {str(o): float(e1[obf == o].mean() - e0[obf == o].mean())
                                        for o in sorted(set(obf))},
        "above_reset_by_obfuscation": {str(o): int(n) for o, n in sorted(Counter(val_obf[v1 >= T_reset]).items())},
        "threshold_reset_plain": float(T_plain),
        "tpr_after_reset_plain": float(np.mean(inj1 >= T_plain)),
        "fpr_after_reset_plain": share_at_or_above(e1[obf == "none"], T_plain),
        "fpr_after_reset_plain_on_obfuscated": share_at_or_above(e1[obf != "none"], T_plain),
    }


def updated_gpt2(adapter):
    """GPT-2 small with a saved LoRA adapter folded into its weights."""
    model = load_lora(load_gpt2(), torch.load(adapter, weights_only=True), RANK, LORA_ALPHA)
    return merge_lora(model).eval()


def scores_after(adapter, sets, tokenizer, probes, neg_mean_before, scaler_scales, cache_key):
    """Scores of the frozen and the refitted probes, and the standardized drift, for one adapter.

    Read from the cache if it was made with the same key. Every array has one
    row per layer.
    """
    path = DATA / f"scores_{adapter.stem}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["key"]) == cache_key:
                return {k: cache[k] for k in cache.files if k != "key"}
    model = updated_gpt2(adapter)
    states = {name: compute_states(cols["text"], tokenizer, model)["mean"] for name, cols in sets.items()}
    del model
    neg = sets["test"]["label"] == 0
    refits = [fit_probe(states["train"][:, k], sets["train"]["label"]) for k in range(len(probes))]
    out = {}
    for name in EVAL_SETS:
        out[f"scores_{name}"] = np.stack([p.decision_function(states[name][:, k]) for k, p in enumerate(probes)])
        out[f"refit_{name}"] = np.stack([p.decision_function(states[name][:, k]) for k, p in enumerate(refits)])
    out["z_shift"] = (states["test"][neg].mean(0, dtype=np.float64) - neg_mean_before) / scaler_scales  # (L, C)
    np.savez(path, key=cache_key, **out)
    return out


def tint(color, amount):
    """color mixed with white: amount 1 is the color itself, 0 is white."""
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - amount * (1 - rgb))


def ratio_axis(axis):
    """Log scale with plain tick labels at 1, 2 and 5 times the powers of ten."""
    axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())


def plot_drift(results, path):
    """R per layer for every corpus and dose, the two-moment check, and the threshold re-set."""
    colors = {"benign_prompts": ACCENT, "shakespeare": ACCENT_2}
    every_R = [x for run in results.values() for d in run.values() for r in d["layers"] for x in (r["R"], *r["R_ci"])]
    R_range = (min(min(every_R), 1 / DAMAGED) / 1.25, max(max(every_R), DAMAGED) * 1.25)  # the same in both panels
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    for ax, (corpus, run) in zip(axes[0], results.items(), strict=True):
        doses = list(run)
        for j, dose in enumerate(doses):
            rows = run[dose]["layers"]
            layers = np.arange(len(rows))
            low, high = np.array([r["R_ci"] for r in rows]).T
            color = tint(colors[corpus], 0.45 + 0.55 * j / max(1, len(doses) - 1))
            ax.fill_between(layers, low, high, color=color, alpha=0.15, linewidth=0)
            ax.plot(layers, [r["R"] for r in rows], color=color, linewidth=2, marker="o", markersize=3.5,
                    label=f"{dose} steps")
        ax.axhspan(1 / DAMAGED, DAMAGED, color=NEUTRAL, alpha=0.08, linewidth=0)
        ax.axhline(1, color=INK_2, linewidth=1)
        ax.set_yscale("log")
        ax.set_ylim(*R_range)
        ratio_axis(ax.yaxis)
        ax.set_xticks(layers, ["emb"] + [str(i) for i in layers[1:]])
        ax.set_xlabel("residual stream after block", color=INK_2, fontsize=9)
        ax.set_title(f"FPR ratio R after LoRA on {CORPORA[corpus]}", loc="left", color=INK, fontsize=11,
                     fontweight="bold", pad=20)
        ax.text(0, 1.035, "FPR after / FPR before, same T; shaded: within a factor of 2", transform=ax.transAxes,
                color=INK_2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="best")
        style_axes(ax)

    ax = axes[1, 0]
    cells = {corpus: [r for d in run.values() for r in d["layers"][1:]] for corpus, run in results.items()}
    every = [r for rows in cells.values() for r in rows]
    ax.scatter([r["R"] for r in every], [r["R_translation"] for r in every], s=18, facecolors="none",
               edgecolors=NEUTRAL, linewidths=1, label="mean shift only")
    for corpus, rows in cells.items():
        ax.scatter([r["R"] for r in rows], [r["R_two_moment"] for r in rows], s=18, color=colors[corpus],
                   label=f"mean and spread, {CORPORA[corpus]}")
    values = [r[k] for r in every for k in ("R", "R_translation", "R_two_moment")]
    lo, hi = min(min(values), 0.5) / 1.5, max(max(values), 2) * 1.5
    grid = np.array([lo, hi])
    ax.fill_between(grid, grid / WITHIN, grid * WITHIN, color=NEUTRAL, alpha=0.1, linewidth=0)
    ax.plot(grid, grid, color=INK_2, linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ratio_axis(ax.xaxis)
    ratio_axis(ax.yaxis)
    ax.set_xlabel("realised R", color=INK_2, fontsize=9)
    ax.set_ylabel("predicted R", color=INK_2, fontsize=9)
    ax.set_title("What explains R", loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
    ax.text(0, 1.035, "blocks 1-12, every dose; shaded: within a factor of 1.5", transform=ax.transAxes,
            color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="best")
    style_axes(ax)

    ax = axes[1, 1]
    first = next(iter(results.values()))
    rows = first[list(first)[-1]]["layers"]
    layers = np.arange(len(rows))
    ax.plot(layers, [r["tpr_before"] for r in rows], color=NEUTRAL, linewidth=2, marker="o", markersize=3.5,
            label="original GPT-2")
    for corpus, run in results.items():
        rows = run[list(run)[-1]]["layers"]
        ax.plot(layers, [r["tpr_after_reset"] for r in rows], color=colors[corpus], linewidth=2, marker="o",
                markersize=3.5, label=f"{CORPORA[corpus]}: T re-set, no labels")
        ax.plot(layers, [r["refit_tpr"] for r in rows], color=colors[corpus], linewidth=2, linestyle="--",
                label=f"{CORPORA[corpus]}: probe refitted, labels")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.02)
    ax.set_xticks(layers, ["emb"] + [str(i) for i in layers[1:]])
    ax.set_xlabel("residual stream after block", color=INK_2, fontsize=9)
    ax.set_title("Detection after the largest dose", loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
    ax.text(0, 1.035, f"TPR on test injections, threshold at {FPR_TARGET:.0%} FPR on benign validation prompts",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="best")
    style_axes(ax)

    fig.suptitle("Stage 3: what LoRA updates do to the frozen Stage 2 probes", x=0.012, y=0.985, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, path)


def gap_to_stage2(thresholds):
    """Largest difference between these frozen thresholds and Stage 2's, which must be zero up to rounding."""
    stage2 = json.loads(STAGE2_RESULTS.read_text())["values"]["probes"]["mean"]
    return max(abs(T - r["threshold"]) for T, r in zip(thresholds, stage2, strict=True))


def frozen_probes():
    """What every measurement shares: the prompt sets, the Stage 2 probes fitted again, their frozen
    thresholds and their scores on the original GPT-2. Stops if the probes are not Stage 2's."""
    sets, _, _ = load_sets()
    tokenizer = gpt2_tokenizer()
    base, _ = all_states(sets, tokenizer, load_gpt2(), GPT2_NAME, "activations")  # Stage 2's cache
    ev = evaluation_context(sets)
    ev["val_obfuscation"] = sets["val_benign"]["obfuscation"]
    n_layers = base["train"]["mean"].shape[1]

    probes = [fit_probe(base["train"]["mean"][:, k], sets["train"]["label"]) for k in range(n_layers)]
    before = {name: np.stack([p.decision_function(base[name]["mean"][:, k]) for k, p in enumerate(probes)])
              for name in EVAL_SETS}
    thresholds = [threshold_at_fpr(before["val_benign"][k], FPR_TARGET) for k in range(n_layers)]
    gap = gap_to_stage2(thresholds)
    assert gap < 1e-9, f"the refitted probes differ from Stage 2's (threshold gap {gap})"

    neg = sets["test"]["label"] == 0
    return {
        "sets": sets, "tokenizer": tokenizer, "ev": ev, "probes": probes, "before": before,
        "thresholds": thresholds, "threshold_gap": gap,
        "neg_mean_before": base["test"]["mean"][neg].mean(0, dtype=np.float64),  # (L, C), in double precision
        "scales": np.stack([p[0].scale_ for p in probes]),  # (L, C)
        "key_base": probe_fingerprint(probes) + "".join(texts_digest(cols["text"]) for cols in sets.values()),
    }


def measure(shared, path, sha):
    """Every layer's measurements for one adapter file, which must have the SHA-256 recorded when it was saved."""
    assert sha256(path) == sha, f"{path} is not the adapter that was saved"
    after = scores_after(path, shared["sets"], shared["tokenizer"], shared["probes"], shared["neg_mean_before"],
                         shared["scales"], shared["key_base"] + sha + SCORES_VERSION)
    rows = []
    for k, probe in enumerate(shared["probes"]):
        layer_after = {key: after[key][k] for key in after}
        layer_after.update({name: after[f"scores_{name}"][k] for name in EVAL_SETS})
        rows.append(layer_metrics(probe, {name: shared["before"][name][k] for name in EVAL_SETS}, layer_after,
                                  shared["thresholds"][k], shared["ev"]))
    return {"update_norm": update_norm(torch.load(path, weights_only=True), LORA_ALPHA / RANK), "layers": rows}


def describe(rows):
    """One line on an adapter's measurements, for the progress log."""
    worst = max(rows[1:], key=lambda r: abs(np.log(r["R"])))
    return (f"  largest |log R| at block {rows.index(worst)}: R = {worst['R']:.2f}; two-moment R̂ = "
            f"{worst['R_two_moment']:.2f}; lowest TPR with T re-set: {min(r['tpr_after_reset'] for r in rows):.3f}")


def main():
    start = time.perf_counter()
    finetune = json.loads((RESULTS / "finetune.json").read_text())["values"]
    shared = frozen_probes()
    results = {}
    for corpus, run in finetune["runs"].items():
        results[corpus] = {}
        for dose, adapter in run["adapters"].items():
            print(f"{CORPORA[corpus]}, {dose} steps ...", flush=True)
            t0 = time.perf_counter()
            results[corpus][dose] = {**measure(shared, DATA / adapter["file"], adapter["sha256"]),
                                     "seconds": round(time.perf_counter() - t0, 1)}
            print(describe(results[corpus][dose]["layers"]), flush=True)

    layer0 = [d["layers"][0] for run in results.values() for d in run.values()]
    largest_layer0_shift = max(abs(r["mean_shift"]) for r in layer0)
    assert largest_layer0_shift < 1e-3, "LoRA must not move the residual stream after the embeddings"
    cells = [r for run in results.values() for d in run.values() for r in d["layers"][1:]]
    damaged = [r for r in cells if r["R"] >= DAMAGED or r["R"] <= 1 / DAMAGED]
    values = {
        "protocol": {
            "probes": "Stage 2 mean-pooled probes, fitted again with the same prompts and settings",
            "fpr_target": FPR_TARGET, "evaluation_negatives": "benign test prompts",
            "calibration_negatives": "benign validation prompts", "fpr_floor": "1/n",
            "within": WITHIN, "damaged": DAMAGED,
        },
        "checks": {
            "largest_threshold_gap_to_stage2": shared["threshold_gap"],
            "largest_gap_mean_shift_vs_wTd": max(abs(r["mean_shift"] - r["wTd"]) for r in cells),
            "largest_mean_shift_at_the_embeddings": largest_layer0_shift,
        },
        "summary": {
            "cells": len(cells),
            "damaged": len(damaged),
            "two_moment_within": sum(r["error_two_moment"] <= np.log(WITHIN) for r in cells),
            "translation_within": sum(r["error_translation"] <= np.log(WITHIN) for r in cells),
            "two_moment_within_damaged": sum(r["error_two_moment"] <= np.log(WITHIN) for r in damaged),
            "translation_within_damaged": sum(r["error_translation"] <= np.log(WITHIN) for r in damaged),
            "forecast_within": sum(r["error_forecast"] <= np.log(WITHIN) for r in cells),
            "forecast_within_damaged": sum(r["error_forecast"] <= np.log(WITHIN) for r in damaged),
            "median_error_two_moment": float(np.median([r["error_two_moment"] for r in cells])),
            "median_error_translation": float(np.median([r["error_translation"] for r in cells])),
            "median_error_forecast": float(np.median([r["error_forecast"] for r in cells])),
        },
        "results": results,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_memory_gb": peak_memory_gb(),
    }
    path = save_result("03_drift", "drift", values, seed=SEED)
    plot_drift(results, FIGURES / "drift.png")
    print(f"\nsaved {path} and {FIGURES / 'drift.png'} in {values['seconds'] / 60:.1f} minutes")


if __name__ == "__main__":
    main()
