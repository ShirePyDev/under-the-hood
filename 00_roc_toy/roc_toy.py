"""Stage 0: a detector can keep its ranking (AUROC) and still lose its operating point.

Two Gaussian classes in two dimensions, a logistic-regression detector, and a
threshold T fixed at a 1% false-positive rate on separate benign calibration
data. Four changes are then applied to the evaluation data while the detector
and T stay frozen, and AUROC, the false-positive rate and the true-positive
rate are measured after each one. Because every score is Gaussian, each
measured rate also has a closed-form prediction, and the two are compared.

Run from the repository root:

    uv run python 00_roc_toy/roc_toy.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from lab.plots import ATTACK, BENIGN, INK, INK_2, NEUTRAL, save, style_axes
from lab.record import save_result

SEED = 0
N_TRAIN = 2_000  # training inputs per class
N_CAL = 1_000  # benign calibration inputs
N_EVAL = 20_000  # evaluation inputs per class
ATTACK_MEAN = np.array([2.0, 0.0])  # the benign mean is (0, 0)
ALPHA = 0.01  # target false-positive rate
ROTATION = 30  # degrees, counterclockwise, for change (d)

CHANGES = {
    "baseline": "no change",
    "a": "every score + 1",
    "b": "every score × 0.5",
    "c": "benign scores + 1",
    "d": "inputs rotated 30°",
}

FIGURES = Path(__file__).resolve().parent / "figures"


def make_data(rng):
    """Draw the training, calibration and evaluation sets, in that order.

    Labels: 0 = benign, 1 = attack. Every x array has shape (n, 2).
    """
    train_benign = rng.normal(size=(N_TRAIN, 2))
    train_attack = rng.normal(size=(N_TRAIN, 2)) + ATTACK_MEAN
    x_cal = rng.normal(size=(N_CAL, 2))
    x_benign = rng.normal(size=(N_EVAL, 2))
    x_attack = rng.normal(size=(N_EVAL, 2)) + ATTACK_MEAN
    x_train = np.vstack([train_benign, train_attack])
    y_train = np.concatenate([np.zeros(N_TRAIN), np.ones(N_TRAIN)])
    return x_train, y_train, x_cal, x_benign, x_attack


def fit_detector(x, y):
    """Logistic regression with scikit-learn's defaults (L2 penalty, C = 1.0)."""
    return LogisticRegression().fit(x, y)


def threshold_at_fpr(cal_scores, alpha=ALPHA):
    """Smallest calibration score t such that at most alpha of the scores are >= t."""
    s = np.sort(np.asarray(cal_scores, dtype=float))
    candidates = np.unique(s)
    n_at_or_above = len(s) - np.searchsorted(s, candidates, side="left")
    return candidates[n_at_or_above <= alpha * len(s)].min()


def rates(s_benign, s_attack, T):
    """AUROC, false-positive rate and true-positive rate. A score >= T is flagged."""
    labels = np.concatenate([np.zeros(len(s_benign)), np.ones(len(s_attack))])
    auroc = roc_auc_score(labels, np.concatenate([s_benign, s_attack]))
    return auroc, np.mean(s_benign >= T), np.mean(s_attack >= T)


def rotate(x, degrees):
    """Rotate every row of x counterclockwise about (0, 0), the benign mean."""
    t = np.deg2rad(degrees)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return x @ R.T


def gaussian_rates(m0, sd0, m1, sd1, T):
    """AUROC, FPR and TPR when benign scores ~ N(m0, sd0²) and attack scores ~ N(m1, sd1²)."""
    auroc = norm.cdf((m1 - m0) / np.hypot(sd0, sd1))
    return auroc, norm.sf((T - m0) / sd0), norm.sf((T - m1) / sd1)


def score_moments(w, b):
    """Mean and standard deviation of the benign and attack scores after every change.

    An input x ~ N(mu, I) gives a score w·x + b ~ N(w·mu + b, |w|²). Returns
    (m0, sd0, m1, sd1) for each change.
    """
    sd = np.linalg.norm(w)
    m0, m1 = b, w @ ATTACK_MEAN + b
    m1_rotated = w @ rotate(ATTACK_MEAN[None, :], ROTATION)[0] + b
    return {
        "baseline": (m0, sd, m1, sd),
        "a": (m0 + 1, sd, m1 + 1, sd),
        "b": (0.5 * m0, 0.5 * sd, 0.5 * m1, 0.5 * sd),
        "c": (m0 + 1, sd, m1, sd),
        "d": (m0, sd, m1_rotated, sd),  # N(0, I) is unchanged by a rotation about 0
    }


def run(seed=SEED):
    """Fit, calibrate, apply the changes, measure, and predict.

    Returns the fitted detector, T, the evaluation scores for every change, the
    measured rates and the Gaussian predictions.
    """
    x_train, y_train, x_cal, x_benign, x_attack = make_data(np.random.default_rng(seed))
    detector = fit_detector(x_train, y_train)
    score = detector.decision_function  # s(x) = w·x + b, the log-odds
    T = float(threshold_at_fpr(score(x_cal)))

    s_benign, s_attack = score(x_benign), score(x_attack)
    scores = {
        "baseline": (s_benign, s_attack),
        "a": (s_benign + 1, s_attack + 1),
        "b": (0.5 * s_benign, 0.5 * s_attack),
        "c": (s_benign + 1, s_attack),
        "d": (score(rotate(x_benign, ROTATION)), score(rotate(x_attack, ROTATION))),
    }
    moments = score_moments(detector.coef_[0], detector.intercept_[0])
    measured, predicted = {}, {}
    for name, (b, a) in scores.items():
        measured[name] = dict(zip(("auroc", "fpr", "tpr"), map(float, rates(b, a, T))))
        predicted[name] = dict(zip(("auroc", "fpr", "tpr"), map(float, gaussian_rates(*moments[name], T))))
    return detector, T, scores, measured, predicted


def print_table(detector, T, measured, predicted):
    w, b = detector.coef_[0], detector.intercept_[0]
    print(f"w = ({w[0]:.3f}, {w[1]:.3f}), b = {b:.3f}, T = {T:.3f}\n")
    print(f"{'':<26}{'measured':^26}{'Gaussian formula':^26}")
    print(f"{'change':<26}" + f"{'AUROC':>8}{'FPR':>9}{'TPR':>9}" * 2)
    for name in CHANGES:
        label = f"{name}: {CHANGES[name]}" if name == "baseline" else f"({name}) {CHANGES[name]}"
        row = "".join(f"{r['auroc']:>8.4f}{r['fpr']:>9.3%}{r['tpr']:>9.2%}" for r in (measured[name], predicted[name]))
        print(f"{label:<26}{row}")


def plot_metrics(results, path):
    """Three panels: AUROC, false-positive rate and true-positive rate for every change."""
    names = list(CHANGES)
    panels = [
        ("auroc", "AUROC", "ranking of attack over benign", NEUTRAL, 1.0, "{:.3f}", StrMethodFormatter("{x:.1f}")),
        ("fpr", "False-positive rate at T", "share of benign inputs flagged", BENIGN, None, "{:.2%}",
         PercentFormatter(1, decimals=0)),
        ("tpr", "True-positive rate at T", "share of attack inputs flagged", ATTACK, 1.0, "{:.0%}",
         PercentFormatter(1, decimals=0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (key, title, subtitle, color, top, fmt, axis_fmt) in zip(axes, panels):
        values = [results[n][key] for n in names]
        top = top or max(values) * 1.35
        ax.bar(range(len(names)), values, width=0.38, color=color)
        for i, v in enumerate(values):
            ax.text(i, v + top * 0.015, fmt.format(v), ha="center", va="bottom", color=INK_2, fontsize=8.5)
        if key == "fpr":
            ax.axhline(ALPHA, color=INK, linewidth=1)
            ax.text(2, ALPHA + top * 0.015, "1% target", ha="center", va="bottom", color=INK, fontsize=8.5)
        ax.set_ylim(0, top)
        ax.set_xticks(range(len(names)), ["Baseline", "(a)", "(b)", "(c)", "(d)"])
        ax.yaxis.set_major_formatter(axis_fmt)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=20)
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)
        style_axes(ax)
    caption = "   ".join(f"({k}) {v}" for k, v in CHANGES.items() if k != "baseline")
    fig.text(0.012, 0.02, f"{caption}.   Detector and threshold T frozen; "
             f"{N_EVAL:,} evaluation inputs per class.", color=INK_2, fontsize=8.5)
    fig.suptitle("Stage 0: AUROC and the operating point under four changes", x=0.012, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    save(fig, path)


def plot_scores(scores, T, results, path):
    """Score histograms before and after change (a), with the frozen threshold."""
    panels = [("baseline", "Baseline"), ("a", "(a) every score + 1")]
    all_scores = np.concatenate([np.concatenate(scores[n]) for n, _ in panels])
    bins = np.linspace(all_scores.min(), all_scores.max(), 90)
    peak = max(np.histogram(s, bins=bins)[0].max() for n, _ in panels for s in scores[n])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, (name, title) in zip(axes, panels):
        s_benign, s_attack = scores[name]
        for s, color, label in ((s_benign, BENIGN, "benign"), (s_attack, ATTACK, "attack")):
            ax.hist(s, bins=bins, color=color, alpha=0.10)
            ax.hist(s, bins=bins, color=color, histtype="step", linewidth=2, label=label)
        ax.axvline(T, color=INK, linewidth=1)
        ax.text(T, 0.98, f" T = {T:.2f}, frozen", transform=ax.get_xaxis_transform(), va="top",
                color=INK, fontsize=8.5)
        r = results[name]
        ax.text(0.01, 0.97, f"FPR {r['fpr']:.2%}\nTPR {r['tpr']:.1%}", transform=ax.transAxes, va="top",
                color=INK, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_xlabel("score s = w·x + b (log-odds)", color=INK_2, fontsize=9)
        style_axes(ax)
    axes[0].set_ylim(0, peak * 1.3)
    axes[0].set_ylabel("inputs per bin", color=INK_2, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    fig.suptitle("Stage 0: scores before and after change (a), threshold frozen", x=0.012, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, path)


def main():
    detector, T, scores, measured, predicted = run()
    print_table(detector, T, measured, predicted)
    values = {
        "w": detector.coef_[0].tolist(),
        "b": float(detector.intercept_[0]),
        "T": T,
        "results": measured,
        "gaussian": predicted,
    }
    path = save_result("00_roc_toy", "stage0", values, seed=SEED)
    plot_metrics(measured, FIGURES / "metrics.png")
    plot_scores(scores, T, measured, FIGURES / "scores.png")
    print(f"\nsaved {path}")
    print(f"saved {FIGURES / 'metrics.png'} and {FIGURES / 'scores.png'}")


if __name__ == "__main__":
    main()
