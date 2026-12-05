# Stage 0: ranking versus operating point

**Question.** Can a detector keep its ranking (AUROC) and still lose its
operating point, the false-positive rate at a fixed threshold?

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

Added after the first run, from `results/stage0.json` and `figures/`.

## Code

| File | What it does |
| --- | --- |
| `roc_toy.py` | Draws the data, fits the detector, sets T, applies the four changes, saves the numbers with `lab.record.save_result`, and draws the two figures. |
| `test_roc_toy.py` | Checks each function, including two sanity checks with known answers: T near 2.326 on 100,000 standard normal scores, and a false-positive rate near 9.2% after a +1 shift. |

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
