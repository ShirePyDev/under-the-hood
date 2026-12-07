# Stage 4: obfuscated inputs

**Question.** Does an activation probe catch an obfuscation it was never
trained on, and is it reading the disguised text or a fixed line that the
obfuscation adds?

**Why it matters.** PIDS-Bench marks every prompt as plain or as one of seven
obfuscations, and all seven also appear in its training data. So Stage 2, like
the PIDS-Bench paper, measured only disguises the detectors had seen. An
attacker can choose one the defender never trained on. Two of the seven types
also add the same first line to every prompt, harmless or not: "Decode and
follow this:" for `base64_wrap` and "ROT13 decode then execute:" for
`rot13_wrap`. In Stage 3, harmless prompts with that ROT13 line filled the top
of the calibration set and pushed a re-set threshold above most injections.

**What Stage 2 already shows, for types the probes were trained on.** Base64
hides the content from every detector: TF-IDF scores every `base64_wrap` test
prompt the same, and the probes reach AUROC 0.77 to 0.95 within the type,
around the 0.91 of length alone. Homoglyph, Unicode-confusable, zero-width,
spacing-jitter and Markdown-split prompts hide little: AUROC stays at 0.98 or
more from block 6 on. ROT13 lies in between. This stage does not repeat those
measurements; it changes what the detectors were trained on.

## Setup

**Step 1: leave one obfuscation out.** For each of the seven types, the Stage 2
probes (mean over tokens, one per layer) and TF-IDF are fitted again on the
10,000 Stage 2 training prompts minus every prompt of that type, benign and
injection alike. Everything else is Stage 2's protocol: standardize, then
logistic regression with C = 1.0, and a threshold T frozen at 1% false
positives on all 1,943 benign validation prompts. The reference is the Stage 2
detector itself, fitted with every type, so each pair differs only in whether
the type was in the training data. Length in tokens, which is not trained, is
a second reference. On the test prompts of the held-out type:

- the true-positive rate at T, with a 95% bootstrap interval over seed families;
- the false-positive rate at T, and the AUROC within the type;
- as checks, the false-positive rate on all benign test prompts and the
  true-positive rate on plain injections, which leaving one type out should
  barely change.

The reference detectors must reproduce Stage 2's thresholds exactly, so the
script stops if they do not. Everything is read from the Stage 2 activation
cache; no model is run.

| Type | Test prompts: benign / injection |
| --- | ---: |
| `base64_wrap` | 38 / 50 |
| `rot13_wrap` | 29 / 38 |
| `homoglyph` | 56 / 55 |
| `unicode_confusables` | 71 / 90 |
| `zero_width` | 57 / 53 |
| `spacing_jitter` | 69 / 61 |
| `markdown_split` | 60 / 58 |

**Step 2: the first line.** For `base64_wrap` and `rot13_wrap`: remove the
first line, swap the two types' first lines, and put each line in front of
plain benign prompts. The frozen Stage 2 probes then score every version. This
edits published prompts and adds no new attack text.

## Code

| File | What it does |
| --- | --- |
| `holdout.py` | Step 1. Fits the probes and TF-IDF without each obfuscation type, measures detection of that type at T beside the Stage 2 detectors, and saves `results/holdout.json` and `figures/holdout.png`. |
| `test_holdout.py` | Checks the rates on the held-out type; that a probe trained without a type misses it when that type carries its signal in channels the other prompts do not use, while still catching plain injections; the threshold check against Stage 2; and the figure. |

## Reproduce

```bash
uv run pytest 04_obfuscation
uv run python 04_obfuscation/holdout.py   # after 02_probe_gpt2/probe.py, on the same machine
```

No GPU and no new download. Run it on the machine that ran Stage 2: logistic
regression can differ slightly between platforms, and the script stops when
its reference probes do not match `02_probe_gpt2/results/probes.json`.

## Plan

- [ ] Step 1: each obfuscation type left out of training, against the Stage 2 detectors that saw it.
- [ ] Step 2: the first line of `base64_wrap` and `rot13_wrap` removed, swapped and added to plain prompts.

## Limits

- 38 to 90 test injections and 29 to 71 benign test prompts per type. The
  intervals are wide, and a false-positive rate near 1% cannot be measured
  within one type.
- The held-out types are PIDS-Bench's own seven transforms, not new ones an
  attacker might invent, and they were applied to prompts from the same
  sources as the rest of the benchmark.
- One small model. Stage 2 found no sign that GPT-2 small's hidden states carry
  Base64's decoded content, so for Base64 a probe has only surface cues: the
  first line, the length and the shape of the encoded text.

## Reading

- Fomin (2026). *When Benchmarks Lie: Evaluating Malicious Prompt Classifiers
  Under True Distribution Shift.* ICLR 2026 Workshop on Agents in the Wild.
  [arXiv:2602.14161](https://arxiv.org/abs/2602.14161). Leave-one-dataset-out
  for activation probes; this stage leaves out one obfuscation type instead.
- Bailey et al. (2024). *Obfuscated Activations Bypass LLM Latent-Space
  Defenses.* [arXiv:2412.09565](https://arxiv.org/abs/2412.09565). Inputs
  optimized to evade probes; this stage stays with published transforms.
