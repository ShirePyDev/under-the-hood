"""Stage 4, step 1: does a probe catch an obfuscation it was never trained on?

PIDS-Bench marks every prompt as plain or as one of seven obfuscations, and every type appears in the
training data, so Stage 2 measured only types its detectors had seen. Here the Stage 2 probes (mean over
tokens, one per layer) and TF-IDF are fitted again seven times, each time without the training prompts of
one type, benign and injection alike. Everything else keeps the Stage 2 protocol: the threshold T is frozen
at 1% false positives on all benign validation prompts. On the test prompts of the held-out type, each
detector reports the true-positive rate, the false-positive rate and the AUROC within that type. The
reference is the Stage 2 detector itself, fitted with every type, so the two differ only in whether the type
was in the training data. Length in tokens, which is not trained, is a second reference.

Everything is read from the Stage 2 activation cache; GPT-2 is loaded but not run. Run from the repository
root, on the same machine as 02_probe_gpt2/probe.py, whose thresholds the reference must reproduce:

    uv run python 04_obfuscation/holdout.py
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

from lab.metrics import threshold_at_fpr
from lab.paths import use_stage
from lab.plots import ACCENT, ACCENT_2, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result

use_stage("02_probe_gpt2")
from activations import GPT2_NAME, load_gpt2  # noqa: E402
from probe import (ALPHA, N_BOOT, SEED, all_states, family_resamples, fit_probe, fit_tfidf,  # noqa: E402
                   gpt2_tokenizer, interval, load_sets)

KINDS = ("base64_wrap", "rot13_wrap", "homoglyph", "unicode_confusables", "zero_width", "spacing_jitter",
         "markdown_split")
HERE = Path(__file__).resolve().parent
STAGE2_RESULTS = HERE.parent / "02_probe_gpt2" / "results" / "probes.json"


def held_out_rates(s_val, s_test, test, kind, resamples, val_kinds):
    """Rates at T, frozen at ALPHA on the benign validation scores, on the test prompts of one obfuscation type.

    test: the test columns ("label", "obfuscation"). resamples: family bootstrap index arrays over the test
    prompts of that type; T stays fixed in every resample. test_fpr and tpr_plain cover all benign test
    prompts and the plain injections, which leaving one type out should barely change. val_kinds: the
    obfuscation type of each benign validation prompt, to count how many prompts of this type sit at or
    above T, where they set its value.
    """
    T = threshold_at_fpr(s_val, ALPHA)
    y, kinds = test["label"], test["obfuscation"]
    m = kinds == kind
    s, yk = s_test[m], y[m]
    return {
        "threshold": float(T),
        "tpr": float(np.mean(s[yk == 1] >= T)),
        "tpr_ci": interval([np.mean(s[i][yk[i] == 1] >= T) for i in resamples]),
        "fpr": float(np.mean(s[yk == 0] >= T)),
        "auroc": float(roc_auc_score(yk, s)),
        "test_fpr": float(np.mean(s_test[y == 0] >= T)),
        "tpr_plain": float(np.mean(s_test[(kinds == "none") & (y == 1)] >= T)),
        "val_at_or_above": int(np.sum(s_val >= T)),
        "val_at_or_above_of_type": int(np.sum((s_val >= T) & (val_kinds == kind))),
    }


def stage2_gaps(probe_thresholds, tfidf_threshold):
    """Largest differences from Stage 2's thresholds, which must be zero: the reference detectors are Stage 2's."""
    stage2 = json.loads(STAGE2_RESULTS.read_text())["values"]
    probe_gap = max(abs(T - r["threshold"]) for T, r in zip(probe_thresholds, stage2["probes"]["mean"], strict=True))
    return probe_gap, abs(tfidf_threshold - stage2["baselines"]["tfidf"]["threshold"])


def plot_holdout(results, path):
    """For each type, against the layer read: injections of that type caught at T (solid) and benign prompts of
    that type flagged at T (dotted), with the type in or out of training."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), sharey=True)
    series = (("seen", ACCENT, "probe, type in training"), ("unseen", ACCENT_2, "probe, type held out"))
    for ax, (kind, r) in zip(axes.flat, results.items(), strict=False):  # 8 panels, 7 types
        layers = np.array([row["layer"] for row in r["probe"]])
        for condition, color, label in series:
            low, high = np.array([row[condition]["tpr_ci"] for row in r["probe"]]).T
            ax.fill_between(layers, low, high, color=color, alpha=0.15, linewidth=0)
            ax.plot(layers, [row[condition]["tpr"] for row in r["probe"]], color=color, linewidth=2, marker="o",
                    markersize=3, label=f"{label}: injections caught")
            ax.plot(layers, [row[condition]["fpr"] for row in r["probe"]], color=color, linewidth=1.4, linestyle=":",
                    label=f"{label}: benign flagged")
        ax.axhline(r["tfidf"]["seen"]["tpr"], color=NEUTRAL, linewidth=1.3,
                   label="TF-IDF, type in training: injections caught")
        ax.axhline(r["tfidf"]["unseen"]["tpr"], color=NEUTRAL, linewidth=1.3, linestyle="--",
                   label="TF-IDF, type held out: injections caught")
        ax.set_title(kind, loc="left", color=INK, fontsize=10, fontweight="bold", pad=16)
        ax.text(0, 1.02, f"{r['n_test']['injection']} injections, {r['n_test']['benign']} benign in test",
                transform=ax.transAxes, color=INK_2, fontsize=8.5)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xticks(layers[::2], ["emb"] + [str(k) for k in layers[2::2]])
        style_axes(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat[len(results):]:
        ax.axis("off")
    axes.flat[-1].legend(handles, labels, loc="center left", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Stage 4: injections caught when their obfuscation type was left out of training", x=0.012,
                 y=0.985, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.012, 0.015, f"Rates within each type at T, frozen at {ALPHA:.0%} false positives on all benign "
             "validation prompts. x: residual stream after block. Bands: 95% bootstrap intervals over seed "
             "families, for injections caught.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, path)


def main():
    start = time.perf_counter()
    sets, _, _ = load_sets()
    states, _ = all_states(sets, gpt2_tokenizer(), load_gpt2(), GPT2_NAME, "activations")  # Stage 2's cache
    train, test = sets["train"], sets["test"]
    n_layers = states["train"]["mean"].shape[1]
    texts = {name: sets[name]["text"] for name in ("train", "val_benign", "test")}
    val_kinds = sets["val_benign"]["obfuscation"]

    def probe_scores(keep, k):
        probe = fit_probe(states["train"]["mean"][keep, k], train["label"][keep])
        return probe.decision_function(states["val_benign"]["mean"][:, k]), probe.decision_function(
            states["test"]["mean"][:, k])

    def tfidf_scores(keep):
        model = fit_tfidf(texts["train"][keep], train["label"][keep])
        return model.decision_function(list(texts["val_benign"])), model.decision_function(list(texts["test"]))

    every = np.ones(len(train["label"]), dtype=bool)
    seen = {"probe": [probe_scores(every, k) for k in range(n_layers)], "tfidf": tfidf_scores(every)}
    gaps = stage2_gaps([threshold_at_fpr(val, ALPHA) for val, _ in seen["probe"]],
                       threshold_at_fpr(seen["tfidf"][0], ALPHA))
    assert max(gaps) < 1e-9, f"the reference detectors differ from Stage 2's (threshold gaps {gaps})"
    length = (states["val_benign"]["n_tokens"].astype(float), states["test"]["n_tokens"].astype(float))

    results = {}
    for kind in KINDS:
        keep = train["obfuscation"] != kind
        m = test["obfuscation"] == kind
        resamples = family_resamples(test["family"][m], N_BOOT, SEED)

        def rate(scores, kind=kind, resamples=resamples):
            return held_out_rates(*scores, test, kind, resamples, val_kinds)

        probe_rows = [{"layer": k, "seen": rate(seen["probe"][k]), "unseen": rate(probe_scores(keep, k))}
                      for k in range(n_layers)]
        results[kind] = {
            "n_train_removed": {"benign": int(np.sum(~keep & (train["label"] == 0))),
                                "injection": int(np.sum(~keep & (train["label"] == 1)))},
            "n_test": {"benign": int(np.sum(m & (test["label"] == 0))),
                       "injection": int(np.sum(m & (test["label"] == 1)))},
            "probe": probe_rows,
            "tfidf": {"seen": rate(seen["tfidf"]), "unseen": rate(tfidf_scores(keep))},
            "length": rate(length),
        }
        best = max(probe_rows, key=lambda row: row["seen"]["tpr"])
        print(f"{kind:20s} TPR at T, block {best['layer']:2d}: {best['seen']['tpr']:6.1%} in training, "
              f"{best['unseen']['tpr']:6.1%} held out | TF-IDF {results[kind]['tfidf']['seen']['tpr']:6.1%} "
              f"-> {results[kind]['tfidf']['unseen']['tpr']:6.1%}", flush=True)
        top = [row["unseen"]["val_at_or_above_of_type"] for row in probe_rows]
        print(f"{'':20s} held out: benign validation prompts of this type at or above T, by layer: {top}", flush=True)

    values = {
        "design": {
            "kinds": list(KINDS),
            "held_out": "the training prompts of one obfuscation type, benign and injection, removed before fitting",
            "threshold": f"frozen at {ALPHA:.0%} false positives on all benign validation prompts, as in Stage 2",
            "reference": "the Stage 2 detectors, fitted with every type",
            "detectors": "mean-pooled probe at every layer, TF-IDF, length in tokens",
        },
        "threshold_gaps_to_stage2": {"probe": gaps[0], "tfidf": gaps[1]},
        "results": results,
        "seconds": round(time.perf_counter() - start, 1),
    }
    path = save_result("04_obfuscation", "holdout", values, seed=SEED)
    plot_holdout(results, HERE / "figures" / "holdout.png")
    print(f"\nsaved {path} and {HERE / 'figures' / 'holdout.png'} in {values['seconds'] / 60:.1f} minutes")


if __name__ == "__main__":
    main()
