# Stage 0: ranking versus operating point

**Question.** Can a detector keep its ranking (AUROC) and still lose its
operating point, the false-positive rate at a fixed threshold?

**Why it matters.** This gap is the main result of my TDSC submission. Here it
is built from two Gaussians and a logistic regression, so every number can be
checked by hand.

## Reading

- **Before predicting (about 30 minutes).** Fawcett (2006), *An introduction to
  ROC analysis*, Pattern Recognition Letters 27(8): §2 and §7.
- **While building.** Fawcett §4.1, on relative versus absolute scores. Hanley
  and McNeil (1982), *The meaning and use of the area under a receiver operating
  characteristic (ROC) curve*, Radiology 143(1): "The Meaning of the Area under
  an ROC Curve", parts I to III.
- **After the run.** Guo et al. (2017), *On Calibration of Modern Neural
  Networks*: reliability diagrams and temperature scaling. Ovadia et al. (2019),
  *Can You Trust Your Model's Uncertainty?*: calibration under dataset shift.

## Before the first run

Commit a dated entry in `log.md` with predictions for AUROC, the false-positive
rate and the true-positive rate at a frozen 1% threshold, under four changes:

- (a) add 1 to every score;
- (b) multiply every score by 0.5;
- (c) add 1 to the benign scores only;
- (d) rotate every input 30° counterclockwise about the benign mean, and keep the probe frozen.

The exact setup is written at the top of the entry, before the predictions.
The same entry holds a proof that AUROC does not change when one strictly
increasing function is applied to all scores. The proof may come after the run.

## What I write

`roc_toy.py`: two Gaussian classes in two dimensions, a logistic-regression
detector, and a threshold set at 1% false-positive rate on separate benign
calibration data. Then apply changes (a) to (d).

## Done when

- [ ] The predictions are committed and pushed before the first run.
- [ ] `uv run python 00_roc_toy/roc_toy.py` runs with a fixed seed.
- [ ] AUROC, false-positive rate and true-positive rate for the baseline and for (a) to (d) are saved with `lab.record.save_result` from a clean commit.
- [ ] Sanity checks with known answers: on 100,000 standard normal calibration scores, the threshold rule gives T within 0.05 of 2.326; with T = 2.326, 100,000 fresh standard normal scores shifted by +1 give a false-positive rate within 0.004 of 0.092.
- [ ] One figure: benign and attack score histograms with the threshold marked, before and after (a).
- [ ] The proof is in `log.md`.
- [ ] One paragraph in `explain.md`, written from memory.
