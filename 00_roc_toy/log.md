# Stage 0 log

Commit each prediction before you run anything. After the run, add the result below it. Never change a committed prediction; if you change your mind, add a new dated entry.

## YYYY-MM-DD: Stage 0, proof and predictions (before any code)

### Setup (fixed before predicting)

- Data: benign inputs are drawn from N((0,0), I) and attack inputs from N((2,0), I), in two dimensions. Random numbers come from NumPy `default_rng(0)`.
- Splits: training, 2,000 per class; calibration, 1,000 benign, separate from training; evaluation, 20,000 per class.
- Detector: scikit-learn `LogisticRegression()` with its default settings (L2 regularization, C = 1.0).
- Score: s(x) = wᵀx + b, the log-odds from `decision_function`, not the probability.
- Threshold: T is the smallest calibration score t such that at most 1% of calibration scores are ≥ t. With 1,000 scores, T is the 10th highest.
- Metrics: AUROC from `roc_auc_score`. FPR is the share of evaluation benign inputs with s ≥ T; TPR is the share of evaluation attack inputs with s ≥ T.
- Changes apply to the evaluation data only; w, b and T stay frozen.
  - (a) Every score: s → s + 1.
  - (b) Every score: s → 0.5 s.
  - (c) Benign scores only: s → s + 1. Attack scores do not change.
  - (d) Every input: x → R x, where R rotates 30° counterclockwise about the benign mean (0, 0). The frozen w and b then score the rotated inputs.

### Proof

Claim: if one strictly increasing function g is applied to every score, benign and attack, AUROC does not change.

(Your proof. It must cover ties.)

Follow-up questions:
1. What breaks if g is only non-decreasing, for example g(s) = round(s)?
2. What happens to AUROC if g is strictly decreasing?

### Predictions

| Change | AUROC | FPR at T | TPR at T | Reason |
| --- | --- | --- | --- | --- |
| Baseline | | | | |
| (a) s + 1, every score | | | | |
| (b) 0.5 s, every score | | | | |
| (c) s + 1, benign only | | | | |
| (d) rotate inputs 30° | | | | |

### Two questions

1. Among (a) to (c), which change looks harmless for AUROC but is not? Why?
2. For one of (a) to (c), the direction of FPR could be the opposite in a different setup. Which change, what decides the direction, and which way does it go here?

### Result (added after the run)

### Did it match? If not, why? (added after the run)