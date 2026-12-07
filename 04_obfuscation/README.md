# Stage 4: obfuscated inputs

**Question.** Does an activation probe catch an obfuscation it was never
trained on, and is it reading the disguised text or a fixed line that the
obfuscation adds?

**Answer so far (step 1 of 2).** Light disguises carry over: a probe that
never saw homoglyph, spacing-jitter or zero-width prompts catches about as
many of them as the Stage 2 probe, and so does TF-IDF. Unicode-confusable and
Markdown-split prompts keep their ranking within the type but lose the
operating point at some layers. The two encodings do not carry over. Without
Base64 or ROT13 in training, the probe cannot tell their harmless prompts from
their injections (AUROC 0.20 to 0.84 and 0.40 to 0.74 within the type), and
their harmless validation prompts take 12 to 19 and 9 to 18 of the 19 places
above the threshold. Detection of plain injections then falls by up to 26 and
36 points while the false-positive rate stays near 1%: the failure of Stage 3,
with a different cause. Step 2 tests whether the probe reacts to the first
line that these two types add.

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

## Results (step 1)

![Stage 4, step 1: for each obfuscation type, injections caught and benign prompts flagged at the frozen threshold, by layer, for the probe fitted with and without that type, with TF-IDF for reference](figures/holdout.png)

**Light disguises carry over.** A probe that never saw homoglyph,
spacing-jitter or zero-width prompts stays within 10 points of the Stage 2
probe at every layer, except at block 12 for zero-width, where it catches more
(100% against 79%). At the best layer it catches 96.4% of homoglyph injections
against 98.2%, 95.1% of spacing-jitter injections against 96.7%, and 100% of
zero-width injections against 98.1%. TF-IDF, which reads only whole words,
catches 87% to 95% of the five character-level types without having seen
them, so these transforms leave most words readable. One cost shows at blocks
11 and 12: without zero-width in training, the probe flags 12.3% and 7.0% of
harmless zero-width prompts, and they take 8 of the 19 places above the
threshold.

**Two types keep their ranking but not the threshold.** For Unicode
confusables, the held-out probe still ranks injections above harmless prompts
of the type almost perfectly (AUROC 0.995 or more at every layer), yet at the
threshold it catches 44% and 30% at the embeddings and block 1, against 89%
and 87%, and 71% against 92% at block 12. Markdown split loses 24 points at
blocks 11 and 12 (72% and 74%, against 97% and 98%) with an AUROC of 0.989 or
more. The scores of these injections fall below a threshold set on other
prompts; the ranking within the type holds.

**The encodings do not carry over.** Without Base64 in training, the probe
flags 32% to 66% of harmless Base64 test prompts, against 0% to 5% for the
Stage 2 probe, and its AUROC within the type falls to 0.20 to 0.84, from 0.88
to 0.95. At blocks 8 and 9 it ranks harmless Base64 prompts above Base64
injections. Where it seems to catch more Base64 injections, at the early
blocks (90% at the embeddings, against 52%), it also flags 47% of the harmless
ones: it flags the type, not the attack. ROT13 is similar: 7% to 52% of
harmless ROT13 prompts flagged, against 0% to 10%, and an AUROC of 0.40 to
0.74, from 0.85 to 0.98.

**And they move the threshold.** The harmless prompts of the held-out type are
also in the calibration set. With Base64 held out, 12 to 19 of the 19 benign
validation prompts at or above T are Base64 (28 of the 1,943 are); with ROT13
held out, 9 to 18 are ROT13 (45 of the 1,943). With the type in training, 0 to
2 are. The threshold rises, and the probe catches fewer plain injections: up
to 26 points fewer with Base64 held out (blocks 3 and 10) and 36 with ROT13
held out (block 12: 57.8% against 93.5%), while the false-positive rate on all
benign test prompts stays between 0.4% and 1.5%. For the other five types,
plain detection moves by less than 3 points. TF-IDF shows the same effect in
its bluntest form: it gives all 28 Base64 validation prompts one identical
score, which ranks 49th with Base64 in training and 4th without it. Without
it, 31 prompts score at or above that value, more than the 19 a 1% threshold
allows, so the threshold jumps from 0.64 to 1.91, above all 28. Only 3
validation prompts stay at or above it, and plain detection falls from 95.9%
to 75.6%.

## Setup

**Step 1: leave one obfuscation out.** For each of the seven types, the Stage 2
probes (mean over tokens, one per layer) and TF-IDF are fitted again on the
10,000 Stage 2 training prompts minus every prompt of that type, benign and
injection alike. Everything else is Stage 2's protocol: standardize, then
logistic regression with C = 1.0, and a threshold T frozen at 1% false
positives on all 1,943 benign validation prompts. The reference is the Stage 2
detector itself, fitted with every type, so each pair differs only in whether
the type was in the training data. Length in tokens, which is not trained, is
a second reference. The script also counts how many of the benign validation
prompts at or above T belong to the held-out type. On the test prompts of the
held-out type:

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
| `test_holdout.py` | Checks the rates on the held-out type; that benign prompts of one type can take every place above the threshold, which pushes it above the plain injections; that a probe trained without a type misses it when that type carries its signal in channels the other prompts do not use, while still catching plain injections; the threshold check against Stage 2; and the figure. |

## Reproduce

```bash
uv run pytest 04_obfuscation
uv run python 04_obfuscation/holdout.py   # after 02_probe_gpt2/probe.py, on the same machine
```

No GPU and no new download. Run it on the machine that ran Stage 2: logistic
regression can differ slightly between platforms, and the script stops when
its reference probes do not match `02_probe_gpt2/results/probes.json`.

## Plan

- [x] Step 1: each obfuscation type left out of training, against the Stage 2 detectors that saw it.
- [ ] Step 2: the first line of `base64_wrap` and `rot13_wrap` removed, swapped and added to plain prompts.

## Limits

- 38 to 90 test injections and 29 to 71 benign test prompts per type. The
  intervals are wide, and a false-positive rate near 1% cannot be measured
  within one type.
- The held-out types are PIDS-Bench's own seven transforms, not new ones an
  attacker might invent, and they were applied to prompts from the same
  sources as the rest of the benchmark.
- Only the training data changes. The held-out type's benign prompts stay in
  the calibration set, which is what lets them move the threshold. Without
  them there, the threshold would not move, but the probe would still fail to
  separate that type's harmless prompts from its injections.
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
