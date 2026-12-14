# Under the Hood

[![ci](https://github.com/ShirePyDev/under-the-hood/actions/workflows/ci.yml/badge.svg)](https://github.com/ShirePyDev/under-the-hood/actions/workflows/ci.yml)

What does an activation-probe guardrail read inside a language model, and why
can it fail when the model changes? This repository rebuilds each part of that
question from scratch, at small scale, so that every step can be inspected.

> Work in progress. These are small experiments for understanding, not research
> results.

## Why this repository exists

An activation probe is a linear classifier on a model's hidden states, used as a
guardrail. In my TDSC submission, one backbone update raised a frozen probe's
false-positive rate at a 1% threshold from 1.01% to 15.12%, while its AUROC fell
by only 0.0058 ([arXiv:2611.19216](https://arxiv.org/abs/2611.19216)). The
ranking survived; the operating point did not.

This repository rebuilds the pieces of that pipeline: the threshold, the model
that produces the hidden states, the probe that reads them, and the fine-tunes
that move them. It also looks at attacks from the defender's side: how prompt
injections and obfuscated inputs appear in those hidden states.

## Results so far

**Stage 0: ranking versus operating point.** Shifting or rescaling every score
of a toy detector leaves its AUROC at 0.9204, yet at the frozen 1% threshold the
false-positive rate moves from 1.13% to 3.48% under one change, and the
true-positive rate falls from 37% to 4.9% under another. Every measured rate
agrees with its closed-form Gaussian prediction within sampling error.
[Details](00_roc_toy/)

![Stage 0: AUROC stays fixed while the false-positive and true-positive rates at the frozen threshold move](00_roc_toy/figures/metrics.png)

**Stage 1: where a hidden state comes from.** GPT-2, written out in plain
PyTorch, loads OpenAI's GPT-2 small weights and matches Hugging Face's
implementation to 1.5 × 10⁻⁴ in the logits and 7.6 × 10⁻⁵ in every hidden
state. Reading its residual stream after every block (a logit lens) shows when
a prediction forms: given "Monday, Tuesday, Wednesday, Thursday,", the middle
blocks settle on " etc", and " Friday" becomes the top guess only at block 10
of 12. The same code, trained from scratch as a 0.8M-parameter character
model, reaches a held-out loss of 1.90 nats per character on Tiny Shakespeare.
[Details](01_build_gpt/)

![Logit lens on GPT-2 small: the most likely next token after every block, for the prompt "Monday, Tuesday, Wednesday, Thursday,"](01_build_gpt/figures/logit_lens.png)

**Stage 2: what a probe reads.** Linear probes on the mean of GPT-2 small's
residual stream separate PIDS-Bench prompt injections from benign prompts with
AUROC 0.993 to 0.996 at every layer, and TF-IDF on the raw text nearly matches
them (0.992). A threshold frozen at 1% false positives shows what AUROC hides:
on PIDS-Bench's hard-benign prompts, the probe's false-positive rate falls from
42.0% at the embeddings to 5.9% after block 11, against 24.9% for TF-IDF, while
it still catches 92.1% of test injections. The same probes on a GPT-2 with
random weights still reach AUROC 0.98 but catch 13 to 26 points fewer
injections at the threshold. Length alone catches 30.6%, and on Base64-wrapped
prompts no probe does clearly better than length. [Details](02_probe_gpt2/)

![Stage 2: AUROC, true-positive rate and hard-benign false-positive rate of linear probes on every layer of GPT-2 small, with TF-IDF and length references](02_probe_gpt2/figures/layers.png)

**Stage 3: what fine-tuning moves.** LoRA updates of GPT-2 small, on benign
prompts or on Tiny Shakespeare, at least double the false-positive rate of the
frozen Stage 2 probes at their 1% threshold in 55 to 61 of 72 layer-dose cells,
across three fine-tuning seeds. The shift of the mean benign score plus the
change in its spread explains the ratio within a factor of 1.5 in 70 to 71 of
the 72 cells, and the same model, fed only stored benign prompts, forecasts it
in 70. The classes stay separable: a probe refitted on the updated model
catches 87% to 96% of injections at 1% false positives. Re-setting the
threshold without labels is not always enough: after 400 steps on benign
prompts, ROT13-wrapped benign prompts fill the top of the calibration set at
the last block, and the re-set threshold catches 5% to 26% of injections while
its false-positive rate stays under 1%. Removing the 133 or 134 ROT13-wrapped
prompts from the fine-tuning data brings it back to 78% to 80%.
[Details](03_drift/)

![Stage 3: the false-positive-rate ratio per layer after each LoRA update, the two-moment model against the realised ratio, and the detection rate after the largest update with a re-set threshold or a refitted probe](03_drift/figures/drift.png)

**Stage 4: obfuscated inputs (step 1 of 2).** Each of PIDS-Bench's seven
obfuscation types is left out of the probes' training in turn. Light
disguises carry over: a probe that never saw homoglyph, spacing-jitter or
zero-width prompts catches about as many of them as the Stage 2 probe, and so
does TF-IDF. The two encodings do not. Without Base64 or ROT13 in training,
the probe cannot tell their harmless prompts from their injections (AUROC 0.20
to 0.84 and 0.40 to 0.74 within the type), and their harmless validation
prompts take 12 to 19 and 9 to 18 of the 19 places above the 1% threshold.
Detection of plain injections then falls by up to 26 and 36 points while the
false-positive rate stays near 1%: the Stage 3 failure, with a different
cause. [Details](04_obfuscation/)

![Stage 4: for each obfuscation type, injections caught and benign prompts flagged at the frozen threshold, by layer, for the probe fitted with and without that type](04_obfuscation/figures/holdout.png)

## Stages

| Stage | Question | Status |
| --- | --- | --- |
| [00 ROC toy](00_roc_toy/) | Can a detector keep its ranking and still lose its operating point? | Done |
| [01 Build GPT](01_build_gpt/) | What computation produces the hidden state that a probe reads? | Done |
| [02 Probe GPT-2](02_probe_gpt2/) | Which layers separate prompt injections from benign prompts, and does a probe read more than wording and length? | Done |
| [03 Drift](03_drift/) | When fine-tuning moves the hidden states, how much of the score change is offset, scale, or lost separation? | Done |
| [04 Obfuscated inputs](04_obfuscation/) | Does a probe catch an obfuscation it was never trained on, and is it reading the disguised text or a fixed line the obfuscation adds? | In progress |

Each stage folder has its own README: the question, the setup, the results,
the code and what to read.

```text
00_roc_toy/     Stage 0: detector, threshold, Gaussian check, figures
01_build_gpt/   Stage 1: GPT-2 in PyTorch, training, check against Hugging Face, logit lens
02_probe_gpt2/  Stage 2: PIDS-Bench data, GPT-2 activations, probes and references
03_drift/       Stage 3: LoRA written out, fine-tunes of GPT-2 small, what they do to the Stage 2 probes
04_obfuscation/ Stage 4: each obfuscation type left out of training, and what the probe reads in obfuscated prompts
lab/            shared helpers: result logging, figure style, thresholds and rates, checked downloads
reading/        the papers behind each stage
```

## Connection to my published work

- **PIDS-Bench**: *Evaluating Prompt-Injection Detectors Under Over-Defense,
  Obfuscation, and Distribution Shift.* IEEE Access, vol. 14, 2026.
  [doi:10.1109/ACCESS.2026.3728186](https://doi.org/10.1109/ACCESS.2026.3728186) ·
  [code and data](https://github.com/ShirePyDev/Prompt-Injection-Detection-System).
  Text-level detectors over-defend on security-related benign prompts. Stages 2
  and 4 ask the same questions one level down, on hidden states.
- **Operating-Point Failure of Frozen Guardrail Probes Under Backbone Updates.**
  Under review at IEEE TDSC.
  [arXiv:2611.19216](https://arxiv.org/abs/2611.19216) ·
  [code](https://github.com/ShirePyDev/frozen-probe-operating-point).
  Stages 0 and 3 rebuild its mechanism at toy scale.

## How this repository works

- Each stage folder holds its code and the tests for that code. `uv run pytest`
  checks every function before an experiment runs.
- Every result is saved with its git commit, random seed and package versions
  (`lab/record.py`), and experiments run only from a clean commit.
- Datasets are downloaded at a pinned version, checked against SHA-256
  checksums, and never committed.
- Shared helpers live in `lab/`.

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the
exact package versions in `uv.lock`. No GPU is needed for Stages 0 to 3.

```bash
uv sync
uv run pytest
uv run python 00_roc_toy/roc_toy.py
```

Each stage's README lists the commands that reproduce its results.

## License and author

The code is released under the [MIT License](LICENSE). The datasets and model
weights are downloaded from their sources and keep their own licenses; none of
them is stored in this repository.

Yusuf Khalid Shire, Kookmin University. I write about AI security at
[yusufkshire.com](https://yusufkshire.com).
