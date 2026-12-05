# Stage 0: ranking versus operating point

**Question.** Can a detector keep its ranking (AUROC) and still lose its
operating point, the false-positive rate at a fixed threshold?

**Answer.** Yes. Shifting or rescaling every score leaves AUROC unchanged to
four decimals, yet at the frozen threshold the false-positive rate triples under
one change and the true-positive rate falls from 37% to 5% under another.

**Why it matters.** This gap is the main result of my TDSC submission. Here it
is rebuilt from two Gaussians and a logistic regression, so every number can be
checked by hand.

## Setup

- **Data.** Benign inputs come from N((0, 0), I) and attack inputs from
  N((2, 0), I), in two dimensions. Training: 2,000 per class. Calibration:
  1,000 benign inputs, separate from training. Evaluation: 20,000 per class.
  Seed 0.
- **Detector.** Logistic regression with scikit-learn's defaults (L2 penalty,
  C = 1.0). The score is the log-odds, s(x) = wᵀx + b.
- **Threshold.** T is the smallest calibration score such that at most 1% of
  calibration scores are ≥ T; with 1,000 scores, the 10th highest. An input is
  flagged when s ≥ T.
- **Changes.** Each is applied to the evaluation data while w, b and T stay
  frozen:
  - (a) every score + 1;
  - (b) every score × 0.5;
  - (c) benign scores + 1, attack scores unchanged;
  - (d) every input rotated 30° counterclockwise about the benign mean, then
    scored by the frozen detector.

## Results

![AUROC, false-positive rate and true-positive rate at the frozen threshold, for the baseline and the four changes](figures/metrics.png)

| Change | AUROC | FPR at T | TPR at T |
| --- | --- | --- | --- |
| Baseline | 0.9204 | 1.130% | 36.98% |
| (a) every score + 1 | 0.9204 | 3.480% | 56.11% |
| (b) every score × 0.5 | 0.9204 | 0.025% | 4.86% |
| (c) benign scores + 1 | 0.8549 | 3.480% | 36.98% |
| (d) inputs rotated 30° | 0.8934 | 1.075% | 28.97% |

The fitted detector is w = (2.017, 0.084) and b = −2.016, and T = 2.689. Every
rate is counted on 20,000 inputs per class. All numbers are in
[`results/stage0.json`](results/stage0.json).

### What it shows

- **(a) and (b) keep the ranking and move the operating point.** Both apply one
  strictly increasing function to every score, so every benign–attack pair keeps
  its order and AUROC stays at 0.9204. At the frozen threshold, (a) raises the
  false-positive rate from 1.13% to 3.48%. (b) almost removes false positives,
  but the true-positive rate falls from 37% to 4.9%. AUROC sees neither change.
- **(c) shifts one class only, so it does change the ranking.** The
  false-positive rate rises exactly as in (a), the true-positive rate does not
  move, and AUROC falls to 0.855 because the classes now overlap more.
- **(d) is a toy backbone update: the inputs move and the detector stays
  frozen.** A rotation about the benign mean leaves N(0, I) unchanged, so the
  false-positive rate stays near 1%. The attack mean moves from (2, 0) to
  (1.73, 1.00), away from the direction w measures, and the true-positive rate
  falls from 37% to 29%. The false-positive rate gives no sign of the drop.
- **Takeaway.** AUROC alone cannot show whether a frozen threshold still works.
  The false-positive and true-positive rates have to be checked at the threshold
  in use, and T recalibrated after the model or the data change.

![Benign and attack score histograms before and after change (a), with the frozen threshold](figures/scores.png)

### Check by hand

Every input is Gaussian with identity covariance, so each class's score
s = wᵀx + b is Gaussian with mean wᵀμ + b and standard deviation ‖w‖. With w, b
and T fixed, and Φ the standard normal CDF:

- AUROC = Φ((m₁ − m₀) / √(σ₀² + σ₁²))
- FPR = 1 − Φ((T − m₀) / σ₀) and TPR = 1 − Φ((T − m₁) / σ₁)

Each change moves these means and standard deviations in a known way; for (d),
the attack mean becomes 2(cos 30°, sin 30°). `roc_toy.py` computes the
predictions (`gaussian` in the results file), and a test checks them against the
measurements.

| Change | AUROC predicted | FPR predicted | TPR predicted |
| --- | --- | --- | --- |
| Baseline | 0.9212 | 0.990% | 37.00% |
| (a) | 0.9212 | 3.326% | 56.49% |
| (b) | 0.9212 | 0.013% | 4.81% |
| (c) | 0.8561 | 3.326% | 37.00% |
| (d) | 0.8949 | 0.990% | 28.85% |

The largest gap is the baseline false-positive rate: 1.130% measured against
0.990% predicted, two standard errors (one standard error is 0.07 percentage
points at this rate and sample size). The false-positive gaps all have the same
sign because every row reuses the same 20,000 benign inputs. The threshold
itself is accurate: its true false-positive rate is 0.99%, against the 1%
target.

## Code

| File | What it does |
| --- | --- |
| `roc_toy.py` | Draws the data, fits the detector, sets T, applies the four changes, computes the Gaussian predictions, saves the numbers with `lab.record.save_result`, and draws the two figures. |
| `test_roc_toy.py` | Checks each function, including two sanity checks with known answers, and checks that every measured rate agrees with its Gaussian prediction. |

## Reproduce

```bash
uv run pytest 00_roc_toy
uv run python 00_roc_toy/roc_toy.py
```

## Reading

- Fawcett (2006), *An introduction to ROC analysis*, Pattern Recognition
  Letters 27(8): §2, §4.1 and §7.
- Hanley and McNeil (1982), *The meaning and use of the area under a receiver
  operating characteristic (ROC) curve*, Radiology 143(1): "The Meaning of the
  Area under an ROC Curve", parts I to III.
- Guo et al. (2017), *On Calibration of Modern Neural Networks*: reliability
  diagrams and temperature scaling.
- Ovadia et al. (2019), *Can You Trust Your Model's Uncertainty?*: calibration
  under dataset shift.
