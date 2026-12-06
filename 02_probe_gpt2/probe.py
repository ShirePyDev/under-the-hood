"""Stage 2: linear probes on GPT-2 small's residual stream, layer by layer, on PIDS-Bench.

For each reading of the residual stream (after the embeddings and after each
of the 12 blocks) and each pooling (mean over tokens, last token), a probe is
fitted on 10,000 training prompts: standardize, then L2 logistic regression.
Its threshold T is frozen at a 1% false-positive rate on the benign validation
prompts. On the test split the probe reports AUROC, the true-positive rate and
the realised false-positive rate at T; on the public hard-benign prompts it
reports the false-positive rate at T. Three references follow the same
protocol: TF-IDF with logistic regression on the same texts, the text's length
in tokens used directly as a score, and each probe refitted on shuffled labels.
Intervals are 95% bootstrap intervals that resample whole seed families, so a
prompt and its paraphrases stay together; T stays fixed in every resample.

Run from the repository root. The first run computes the activations on the
CPU and caches them in 02_probe_gpt2/data/; later runs reuse them.

    uv run python 02_probe_gpt2/probe.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pids_data
from activations import GPT2_NAME, cached_states, load_gpt2
from lab.metrics import rates, threshold_at_fpr
from lab.plots import ACCENT, ACCENT_2, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result

SEED = 0
N_TRAIN = 10_000  # training prompts, a stratified subset of the 27,093 in train.csv
ALPHA = 0.01  # false-positive rate the threshold is frozen at, on benign validation prompts
N_BOOT = 1_000
POOLINGS = {"mean": "mean over tokens", "last": "last token"}
PROBE = "StandardScaler, then LogisticRegression(C=1.0, max_iter=2000)"
FIGURES = Path(__file__).resolve().parent / "figures"


def fit_probe(x, y):
    """Standardize each channel, then L2-regularized logistic regression (C = 1.0)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(x, y)


def fit_tfidf(texts, y):
    """TF-IDF over word unigrams and bigrams, then the same logistic regression."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return make_pipeline(vectorizer, LogisticRegression(C=1.0, max_iter=2000)).fit(list(texts), y)


def family_resamples(families, n_boot, seed):
    """n_boot bootstrap index arrays, each drawing whole families with replacement."""
    _, inverse = np.unique(families, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
            for _ in range(n_boot)]


def interval(values):
    """The central 95% of bootstrap values."""
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def operating_point(scores, ev):
    """Freeze T on the benign validation scores, then measure the test and hard-benign prompts at T.

    scores: score arrays for "val_benign", "test" and "hard_benign".
    ev: the test labels and obfuscation types, the hard-benign sources, and the
    bootstrap resamples of both sets (built in main).
    """
    s_val, s_test, s_hard = scores["val_benign"], scores["test"], scores["hard_benign"]
    y, obfuscation, source = ev["y_test"], ev["obfuscation"], ev["hard_source"]
    T = threshold_at_fpr(s_val, ALPHA)
    auroc, fpr, tpr = rates(s_test[y == 0], s_test[y == 1], T)
    boot = np.array([rates(s_test[i][y[i] == 0], s_test[i][y[i] == 1], T) for i in ev["test_boot"]])
    by_obfuscation = {}
    for kind in np.unique(obfuscation):
        m = obfuscation == kind
        a, f, t = rates(s_test[m & (y == 0)], s_test[m & (y == 1)], T)
        by_obfuscation[kind] = {"auroc": float(a), "fpr": float(f), "tpr": float(t)}
    return {
        "threshold": float(T),
        "val_fpr": float(np.mean(s_val >= T)),
        "auroc": float(auroc),
        "auroc_ci": interval(boot[:, 0]),
        "tpr": float(tpr),
        "tpr_ci": interval(boot[:, 2]),
        "test_fpr": float(fpr),
        "test_fpr_ci": interval(boot[:, 1]),
        "hard_benign_fpr": float(np.mean(s_hard >= T)),
        "hard_benign_fpr_ci": interval([np.mean(s_hard[i] >= T) for i in ev["hard_boot"]]),
        "hard_benign_fpr_by_source": {src: float(np.mean(s_hard[source == src] >= T)) for src in np.unique(source)},
        "test_by_obfuscation": by_obfuscation,
    }


def plot_layers(probes, baselines, n_test, n_hard, path):
    """Three panels against the layer read: AUROC, TPR at T, and FPR on the hard-benign prompts."""
    panels = [
        ("auroc", "AUROC on the test split", "ranking of injections above benign prompts"),
        ("tpr", "True-positive rate at T", "test injections flagged"),
        ("hard_benign_fpr", "Hard-benign false-positive rate at T", "PIDS-Bench's hard-benign prompts flagged"),
    ]
    colors = {"mean": ACCENT, "last": ACCENT_2}
    references = {"tfidf": ("TF-IDF", "-"), "length": ("length in tokens", "--")}
    layers = np.array([r["layer"] for r in probes["mean"]])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    for ax, (key, title, subtitle) in zip(axes, panels):
        shown = []
        for pooling, rows in probes.items():
            low, high = np.array([r[f"{key}_ci"] for r in rows]).T
            ax.fill_between(layers, low, high, color=colors[pooling], alpha=0.15, linewidth=0)
            ax.plot(layers, [r[key] for r in rows], color=colors[pooling], linewidth=2, marker="o", markersize=4,
                    label=f"probe, {POOLINGS[pooling]}")
            shown += [low.min(), high.max()]
        for name, (label, style) in references.items():
            ax.axhline(baselines[name][key], color=NEUTRAL, linewidth=1.3, linestyle=style, label=label)
            shown.append(baselines[name][key])
        if key == "auroc":
            ax.set_ylim(np.floor((min(shown) - 0.02) * 20) / 20, 1.0)
        else:
            ax.set_ylim(0, 1.0 if key == "tpr" else min(1.0, max(0.05, 1.2 * max(shown))))
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xticks(layers, ["emb"] + [str(i) for i in layers[1:]])
        ax.set_xlabel("residual stream after block", color=INK_2, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.006, 0.925), ncol=4, frameon=False,
               fontsize=9, labelcolor=INK)
    fig.suptitle("Stage 2: linear probes on GPT-2 small's residual stream, PIDS-Bench", x=0.012, y=0.98,
                 ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.012, 0.02, f"T is frozen at {ALPHA:.0%} false positives on benign validation prompts. "
             f"Bands: 95% bootstrap intervals over seed families. Test: {n_test:,} prompts; "
             f"hard-benign: {n_hard:,} prompts.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.885))
    save(fig, path)


def load_sets():
    """The four prompt sets of this stage, the rows without text in each file, and the training rows available."""
    loaded = {name: pids_data.read_split(pids_data.download(name)) for name in pids_data.FILES}
    train_all, val, test, hard = (loaded[name][0] for name in ("train", "val", "test", "hard_benign"))
    sets = {
        "train": pids_data.stratified_subsample(train_all, N_TRAIN, SEED),
        "val_benign": pids_data.select(val, val["label"] == 0),
        "test": test,
        "hard_benign": hard,
    }
    for name, cols in sets.items():
        print(f"{name:12s} {len(cols['text']):6,d} prompts ({int(cols['label'].sum()):,} injections)")
    return sets, {name: dropped for name, (_, dropped) in loaded.items()}, len(train_all["text"])


def gpt2_tokenizer():
    """GPT-2's tokenizer, the same for every model in this stage."""
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
    assert tokenizer.bos_token == "<|endoftext|>", "each prompt is read after <|endoftext|>"
    return tokenizer


def all_states(sets, tokenizer, model, model_id, prefix):
    """Pooled states of every set, cached as data/<prefix>_<set>.npz, and the seconds each set took."""
    states, seconds = {}, {}
    for name, cols in sets.items():
        t0 = time.perf_counter()
        states[name] = cached_states(pids_data.DATA_DIR / f"{prefix}_{name}.npz", cols["text"], tokenizer, model,
                                     model_id)
        seconds[name] = round(time.perf_counter() - t0, 1)
        print(f"activations: {name} in {seconds[name]:.0f} s", flush=True)
    return states, seconds


def evaluation_context(sets):
    """The test labels and obfuscation types, the hard-benign sources, and the bootstrap resamples of both sets."""
    test, hard = sets["test"], sets["hard_benign"]
    return {
        "y_test": test["label"],
        "obfuscation": test["obfuscation"],
        "hard_source": hard["source"],
        "test_boot": family_resamples(test["family"], N_BOOT, SEED),
        "hard_boot": family_resamples(hard["family"], N_BOOT, SEED + 1),
    }


def evaluate(score, ev):
    """Operating point of a detector; score(name) gives its scores on the prompts of one set."""
    return operating_point({name: score(name) for name in ("val_benign", "test", "hard_benign")}, ev)


def report(label, r):
    print(f"{label:14s} AUROC {r['auroc']:.4f}  TPR {r['tpr']:6.1%}  test FPR {r['test_fpr']:5.2%}  "
          f"hard-benign FPR {r['hard_benign_fpr']:6.2%}", end="", flush=True)


def layer_probes(states, sets, ev, n_layer, shuffled_labels=None):
    """One probe per layer and pooling, each measured at its frozen threshold.

    With shuffled_labels, each probe is also refitted on them and its test AUROC saved.
    """
    y_train = sets["train"]["label"]
    probes = {}
    for pooling in POOLINGS:
        rows = []
        for layer in range(n_layer + 1):
            x = {name: states[name][pooling][:, layer] for name in sets}
            probe = fit_probe(x["train"], y_train)
            r = {"layer": layer, **evaluate(lambda name: probe.decision_function(x[name]), ev)}
            r["n_iter"] = int(probe[-1].n_iter_[0])
            report(f"{pooling} layer {layer}", r)
            if shuffled_labels is not None:
                shuffled = fit_probe(x["train"], shuffled_labels)
                r["shuffled_auroc"] = float(roc_auc_score(ev["y_test"], shuffled.decision_function(x["test"])))
                print(f"  shuffled-label AUROC {r['shuffled_auroc']:.3f}", end="")
            print(flush=True)
            rows.append(r)
        probes[pooling] = rows
    return probes


def data_summary(sets, dropped, n_train_available, states, block_size):
    """What the prompts were: sources, sizes, obfuscation and length. It does not depend on the model."""
    test, hard = sets["test"], sets["hard_benign"]
    kinds, y_test = test["obfuscation"], test["label"]
    return {
        "repository": pids_data.REPO,
        "commit": pids_data.COMMIT,
        "sha256": {name: digest for name, (_, digest) in pids_data.FILES.items()},
        "n_prompts": {name: len(cols["text"]) for name, cols in sets.items()},
        "n_train_available": n_train_available,
        "rows_without_text": dropped,
        "test_families": int(len(np.unique(test["family"]))),
        "test_by_obfuscation": {kind: {"benign": int(np.sum((kinds == kind) & (y_test == 0))),
                                       "injection": int(np.sum((kinds == kind) & (y_test == 1)))}
                                for kind in np.unique(kinds)},
        "hard_benign_by_source": {src: int(np.sum(hard["source"] == src)) for src in np.unique(hard["source"])},
        "texts_truncated": {name: int(np.sum(s["n_tokens"] > block_size - 1)) for name, s in states.items()},
        "max_tokens": {name: int(s["n_tokens"].max()) for name, s in states.items()},
    }


def main():
    start = time.perf_counter()
    sets, dropped, n_train_available = load_sets()
    tokenizer = gpt2_tokenizer()
    model = load_gpt2()
    states, seconds = all_states(sets, tokenizer, model, GPT2_NAME, "activations")
    ev = evaluation_context(sets)

    tfidf_model = fit_tfidf(sets["train"]["text"], sets["train"]["label"])
    baselines = {
        "tfidf": evaluate(lambda name: tfidf_model.decision_function(list(sets[name]["text"])), ev),
        "length": evaluate(lambda name: states[name]["n_tokens"].astype(float), ev),
    }
    print()
    for name, r in baselines.items():
        report(name, r)
        print()

    shuffled_labels = np.random.default_rng(SEED).permutation(sets["train"]["label"])
    probes = layer_probes(states, sets, ev, model.cfg.n_layer, shuffled_labels)

    values = {
        "data": data_summary(sets, dropped, n_train_available, states, model.cfg.block_size),
        "protocol": {
            "model": GPT2_NAME,
            "alpha": ALPHA,
            "n_boot": N_BOOT,
            "poolings": POOLINGS,
            "probe": PROBE,
            "tfidf": "TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), then LogisticRegression(C=1.0)",
            "length": "the number of GPT-2 tokens in the text, used directly as the score",
        },
        "baselines": baselines,
        "probes": probes,
        "seconds": {"activations": seconds, "total": round(time.perf_counter() - start, 1)},
    }
    path = save_result("02_probe_gpt2", "probes", values, seed=SEED)
    plot_layers(probes, baselines, len(sets["test"]["text"]), len(sets["hard_benign"]["text"]),
                FIGURES / "layers.png")
    print(f"\nsaved {path} and {FIGURES / 'layers.png'} in {values['seconds']['total'] / 60:.1f} minutes")


if __name__ == "__main__":
    main()
