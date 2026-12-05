"""Operating-point metrics shared by the stages: a threshold frozen at a target
false-positive rate, and AUROC and the rates at that threshold."""

import numpy as np
from sklearn.metrics import roc_auc_score


def threshold_at_fpr(cal_scores, alpha=0.01):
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
