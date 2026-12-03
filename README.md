# Under the Hood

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

Here I build the pieces of that pipeline myself: the threshold, the model that
produces the hidden states, the probe that reads them, and the fine-tunes that
move them. I also look at attacks from the defender's side: how prompt
injections and obfuscated inputs appear in those hidden states.

## Stages

| Stage | Question | Status |
| --- | --- | --- |
| [00 ROC toy](00_roc_toy/) | Can a detector keep its ranking and still lose its operating point? | Not started |
| [01 Build GPT](01_build_gpt/) | What computation produces the hidden state that a probe reads? | Not started |
| [02 Probe GPT-2](02_probe_gpt2/) | Which layers separate prompt injections from benign prompts, and does the probe read meaning or only wording? | Not started |
| [03 Drift](03_drift/) | When fine-tuning moves the hidden states, how much of the score change is offset, scale, or lost separation? | Not started |
| 04 Obfuscated inputs | Do the character-level obfuscations from PIDS-Bench get prompt injections past an activation probe, and how does the probe compare with text detectors? | Planned |

Each stage folder has its own README: the question, what to read first, what I
write by hand, and when the stage counts as done.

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

## How I work here

- Before every run, I commit a dated prediction in that stage's `log.md`. After
  the run I add the result below it, and I never change a committed prediction.
- Every result is saved with its git commit and random seed (`lab/record.py`).
- I write the core methods by hand: the threshold, the model, the probe and the
  score decomposition. Shared helpers, such as result logging, live in `lab/`.
- When a stage is done, I explain it from memory in [`explain.md`](explain.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python 00_roc_toy/roc_toy.py
```
