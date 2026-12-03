# Stage 2: what a probe reads

**Question.** Which GPT-2 layers linearly separate prompt injections from
benign prompts, and does the probe read what a prompt means, or only its words?

**Why it matters.** In PIDS-Bench, a fine-tuned text detector flagged about one
in three security-related benign prompts. A probe on hidden states could learn
the same shortcut. This stage measures whether it does.

## Read first

- Alain and Bengio (2016). *Understanding intermediate layers using linear classifier probes.*
- Hewitt and Liang (2019). *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP.
- Belinkov (2022). *Probing Classifiers: Promises, Shortcomings, and Advances.* Computational Linguistics 48(1).

## Data

A fixed subset of the public PIDS-Bench release. Training, calibration and test
prompts must not overlap. Record the SHA-256 of every data file in `log.md`.

## What I write

- `hooks.py`: read the residual stream after every block.
- `probe.py`: mean-pool over tokens, standardize, fit an L2-regularized
  logistic regression, and set the threshold at 1% false-positive rate on
  calibration negatives.

## Done when

- [ ] AUROC for every layer over 5 seeds, with the pooling rule written down.
- [ ] Permutation check: with shuffled labels, AUROC is near 0.5 at every layer. (This is a sanity check. It is not Hewitt and Liang's control task, which gives each word type a random label.)
- [ ] Wording baseline: TF-IDF with logistic regression on the same split. If it matches the probe, the probe may be reading words rather than meaning.
- [ ] True-positive rate at the frozen 1% threshold, for every layer.
- [ ] One paragraph in `explain.md`.

## Limits

GPT-2 small is not instruction-tuned. This stage measures how its hidden states
encode injection-like text, not whether the model would follow an injection.
