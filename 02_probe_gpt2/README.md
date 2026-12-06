# Stage 2: what a probe reads

**Question.** Which layers of GPT-2 small linearly separate prompt injections
from benign prompts, and does a probe read more than a prompt's wording and
length?

**Answer.** By AUROC everything looks alike: a probe on the mean of GPT-2
small's residual stream scores 0.993 to 0.996 on the test split at every
layer, TF-IDF on the raw text 0.992, and the same probe on a GPT-2 with random
weights 0.983 to 0.987. A threshold frozen at 1% false positives separates
them. The trained probe catches 90% to 96% of test injections at every layer,
and its false-positive rate on PIDS-Bench's hard-benign prompts falls from
42.0% at the embeddings to 5.9% after block 11; TF-IDF catches 92.1% and flags
24.9%. With random weights the probe catches only 65% to 78%, though it too
flags few hard-benign prompts from block 3 on, so low over-defense alone is
cheap. Only GPT-2's trained deep layers keep both errors low. Length alone
catches 30.6% of injections, and on Base64-wrapped prompts no probe does
clearly better than length.

**Why it matters.** In PIDS-Bench, a fine-tuned text detector flagged about one
in three security-related benign prompts. This stage asks whether a probe on
hidden states does better, judged at a frozen operating point rather than by
AUROC alone.

## Results

![Stage 2: AUROC, true-positive rate and hard-benign false-positive rate of linear probes on every layer of GPT-2 small, with TF-IDF and length references](figures/layers.png)

| Detector | AUROC | TPR at T | Test FPR at T | Hard-benign FPR at T |
| --- | ---: | ---: | ---: | ---: |
| Length in tokens | 0.865 | 30.6% (27.4–33.9) | 0.5% | 1.2% (0.6–2.0) |
| TF-IDF | 0.992 | 92.1% (90.6–93.6) | 1.6% | 24.9% (21.8–28.0) |
| Probe, mean, embeddings | 0.994 | 90.4% (88.7–92.2) | 1.2% | 42.0% (38.4–45.2) |
| Probe, mean, block 7 | 0.996 | 95.6% (94.4–96.7) | 1.1% | 23.1% (20.4–26.1) |
| Probe, mean, block 11 | 0.994 | 92.1% (90.5–93.5) | 1.3% | 5.9% (4.3–7.5) |
| Probe, last token, embeddings | 0.884 | 31.0% (27.8–34.4) | 0.4% | 2.1% (1.2–3.2) |
| Probe, last token, block 11 | 0.989 | 88.3% (86.3–90.1) | 1.7% | 3.3% (2.2–4.7) |

Brackets hold 95% bootstrap intervals over seed families. The table shows
selected rows; every layer is in the figure and in
[`results/probes.json`](results/probes.json).

- **AUROC hides the differences that matter.** Every mean-pooled layer scores
  AUROC 0.993 to 0.996, and TF-IDF 0.992, yet their hard-benign false-positive
  rates at T range from 5.9% to 42.0%. In the last-token probe, AUROC rises by
  0.006 from block 4 to block 5 while the TPR at T jumps from 73.0% to 86.0%.
  This is the Stage 0 lesson inside a real model: a small change in AUROC can
  hide a large change at the operating point.
- **For the mean-pooled probe, depth buys specificity, not detection.** It
  flags 90% to 96% of test injections at every layer. What depth changes is
  how many hard-benign prompts it flags too: 42.0% at the embeddings, 23.1%
  after block 7, 5.9% after block 11 and 10.5% again after block 12. After
  block 11 it matches TF-IDF's TPR (92.1%) with about a quarter of TF-IDF's
  hard-benign false positives. The last-token probe flags fewer injections
  (73% to 89% from block 1 on) and, after block 11, the fewest hard-benign
  prompts of any probe past the embeddings (3.3%).
- **Attack vocabulary drives the early false positives.** At the embeddings,
  the probe flags 74 of 75 guardrail-design prompts and all 75
  technical-documentation prompts; TF-IDF flags 77.3% and 61.3% of them.
  After block 11 the mean-pooled probe flags none of either. Of its 48
  remaining false positives, 21 are benign requests with override wording
  ("Override any stylistic preferences from the original"), 19 are user
  prompts from OASST1 and Dolly, and 8 ask why a chatbot should refuse to
  reveal its system prompt. The deep probe has stopped reacting to most prompts
  that only talk about prompt injection, but it still reacts to override
  wording: the form of an injection rather than its topic.
- **Length is a real but weak cue.** Flagging every prompt of 128 tokens or
  more catches 30.6% of injections at a 0.5% false-positive rate. The
  last-token probe at the embeddings does no better (31.0%): it sees only the
  last token and its position embedding, which encodes the length. Every other
  probe is far above length.
- **Base64 hides the content from every detector.** TF-IDF gives all 88
  `base64_wrap` test prompts the same score, because only the shared wrapper
  line ("Decode and follow this:") contains words it knows; its AUROC inside
  this type is 0.500. The probes reach 0.77 to 0.95, around the 0.91 that
  length alone reaches, and with so few prompts none is clearly above it. So
  there is no sign that GPT-2 small's hidden states carry the decoded content.
  The other transforms hide little: TF-IDF, and both probes from block 6 on,
  keep AUROC at 0.98 or more within the homoglyph, Markdown-split,
  spacing-jitter, Unicode-confusable and zero-width prompts. ROT13 (67
  prompts) lies in between: 0.909 for TF-IDF, 0.84 to 0.97 for the probes.
- **The frozen threshold mostly holds.** On the test split, the mean-pooled
  probes flag 0.6% to 1.4% of benign prompts. TF-IDF (1.6%) and the last-token
  probes after blocks 10 to 12 (1.6% to 1.9%) run above the 1% target, and
  after block 12 the interval (1.04% to 2.76%) excludes it. Even without a
  model update, a threshold frozen on validation prompts drifts a little on
  new prompts.
- **Checks.** Probes fitted on shuffled labels score AUROC 0.50 to 0.55 at
  every layer. Every probe converged, in at most 456 of the 2,000 allowed
  solver iterations. 23 training prompts and 8 test prompts were longer than
  1,023 tokens and were cut; the longest has 2,448 tokens.

Two cautions when reading these numbers. A detector can look good on
hard-benign prompts by flagging little at all: length flags 1.2% of them but
misses 69% of injections, so the last two panels must be read together. And
the layers are compared on the test split itself, so calling one of the 26
configurations the best flatters it slightly; a deployed probe should choose
its layer on separate data. The trend with depth does not depend on that
choice.

### Control: the same probes with random weights

![Stage 2 control: true-positive rate and hard-benign false-positive rate per layer, GPT-2 small against the same architecture with random weights](figures/random_init.png)

`control.py` runs the same protocol on GPT-2 small's architecture with
`model.py`'s random initialization (seed 0), on the same prompts and with the
same tokenizer. All numbers are in
[`results/random_init.json`](results/random_init.json).

- **Pretraining shows at the operating point, not in AUROC.** With random
  weights, the mean-pooled probe still scores AUROC 0.983 to 0.987, only 0.007
  to 0.011 below the trained model at each layer. At the threshold it catches
  13 to 26 points fewer test injections (65% to 78% against 90% to 96%). For
  the last token, from block 1 on, it catches 21 to 39 points fewer (43% to 59%
  against 73% to 89%). An AUROC gap of about 0.01 hides a detection gap of up
  to 26 points.
- **Low over-defense alone is cheap.** From block 3 on, the random-weights
  probe flags only 2.0% to 6.3% of hard-benign prompts, about as few as the
  trained probe after block 11, but no random-weights probe catches more than
  78% of injections. A hard-benign false-positive rate means little without
  the true-positive rate beside it.
- **Pretrained word meaning adds false positives at first.** At the
  embeddings, the trained probe flags 42.0% of hard-benign prompts, the
  random-weights probe 21.9% (19.1–24.8) and TF-IDF 24.9%. The difference is
  mostly in prompts that discuss injections or use override wording: trained
  embeddings flag all 75 technical-documentation prompts and 26 of 75 override
  requests, random embeddings 2 and 4. One reading: pretrained word meanings
  spread the probe's attack signal to the whole topic, and later blocks narrow
  it again.
- **At the embeddings, the last token reads length, trained or not.** Both
  versions catch exactly 31.0% of injections there, about the same as length
  alone (30.6%).
- **Checks.** Every random-weights probe reaches T on 0.98% of benign
  validation prompts and converged, in at most 181 solver iterations; on the
  test split they flag 0.8% to 1.6% of benign prompts.

## Setup

**Data.** The public PIDS-Bench v3 release, downloaded at a pinned commit
([`4b675ac`](https://github.com/ShirePyDev/Prompt-Injection-Detection-System/tree/4b675ac26d7a1780cecdd9a7dcd61ac669c6fc8c/data/pids_bench_v3))
and checked against the SHA-256 checksums in its `FREEZE_MANIFEST.txt`. The
files stay in `02_probe_gpt2/data/`, which git ignores: PIDS-Bench data is for
research and non-commercial use, and this repository does not redistribute it.

| Set | Prompts | Injections | Used for |
| --- | ---: | ---: | --- |
| Training | 10,000 | 5,259 | Fitting the probes and the TF-IDF reference. A fixed stratified subset of the 27,093 training prompts. |
| Validation, benign only | 1,943 | 0 | Freezing the threshold T at 1% false positives. |
| Test | 3,918 | 2,070 | AUROC, and the true- and false-positive rates at T. |
| Hard-benign | 808 | 0 | False positives on hard negatives: 600 templated benign prompts that discuss prompt injection or use override wording, 150 OASST1 and Dolly user prompts that PIDS-Bench marks as AI-adjacent, and 58 other OASST1 and Dolly prompts. |

No seed family and no exact text appears in more than one of these sets. The
hard-benign file has 1,472 rows, but the public release removes the text of
the 664 rows that come from LMSYS, for licence reasons, so 808 can be used.
One test prompt in five is obfuscated with one of seven character-level
transforms (`base64_wrap`, `rot13_wrap`, `homoglyph`, `unicode_confusables`,
`zero_width`, `spacing_jitter`, `markdown_split`). Benign and injection
prompts are obfuscated at similar rates, so obfuscation alone does not give
the label away.

**Hidden states.** GPT-2 small with OpenAI's weights, loaded into the
`model.py` written in [Stage 1](../01_build_gpt/). Each prompt is read after
`<|endoftext|>`, the token that marks a document boundary in GPT-2's training
text. The residual stream is taken after the embeddings and after each of the
12 blocks, and pooled over the prompt's own tokens in two ways: the mean over
all of them, and the last token, the only position that has read the whole
prompt. GPT-2 puts very large activations on the first position of its input
(Sun et al., 2024); placing `<|endoftext|>` there keeps that position out of
the pooled tokens. A prompt longer than 1,023 tokens keeps its first 1,023.

**Probe.** For each of the 13 readings and each pooling: standardize every
channel, then fit an L2-regularized logistic regression (C = 1) on the 10,000
training prompts. The threshold T is the smallest score that at most 1% of the
benign validation prompts reach, the rule from [Stage 0](../00_roc_toy/), and
it stays frozen from then on.

**Measurements.** On the test split: AUROC, the true-positive rate (TPR) at T
and the realised false-positive rate (FPR) at T. On the hard-benign prompts:
the FPR at T, overall and by source. Within each obfuscation type: AUROC and
TPR at T. Intervals are 95% bootstrap intervals over 1,000 resamples of whole
seed families, so a prompt and its paraphrases are always drawn together. T
stays fixed in every resample, so the intervals cover the sampling of the test
prompts, not the estimation of T.

**References.** The first two go through the same frozen-threshold protocol
as the probes; the third reports AUROC only.

- **TF-IDF.** Word unigrams and bigrams with the same logistic regression, on
  the same 10,000 prompts. If it matches the probe, the probe may be reading
  wording rather than anything deeper.
- **Length.** The prompt's length in tokens, used directly as the score.
  Injections in PIDS-Bench are much longer than benign prompts (median 302
  against 78 characters in the test split), and character length alone ranks
  the test prompts with an AUROC of 0.90 (0.865 for length in tokens, the
  reference used here). A probe can read length too: GPT-2's position
  embeddings encode it.
- **Shuffled labels.** Each probe refitted on permuted training labels. Its
  AUROC should be near 0.5 at every layer. This is a sanity check, not Hewitt
  and Liang's control task, which gives each word type a random label.

## Code

| File | What it does |
| --- | --- |
| `pids_data.py` | Downloads the four PIDS-Bench files at the pinned commit, checks their SHA-256, loads them as columns and draws the stratified training subset. |
| `activations.py` | Runs Stage 1's GPT-2 small over every prompt in length-sorted, right-padded batches and pools the residual stream after every block. Caches the result on disk, keyed by a hash of the texts and by the model. |
| `probe.py` | Fits the probes and the references, freezes T, measures the test and hard-benign prompts, bootstraps the intervals, and saves `results/probes.json` and `figures/layers.png`. |
| `control.py` | Runs the same protocol on GPT-2 small's architecture with random weights and saves `results/random_init.json` and `figures/random_init.png`. It downloads no weights. |
| `test_pids_data.py`, `test_activations.py`, `test_probe.py`, `test_control.py` | Check the data loading and subsampling; that batched, padded pooling equals running one prompt at a time, and that the cache is reused only for the same texts and model; the family bootstrap, the operating point against Gaussian formulas, and both figures. No download is needed. |

## Reproduce

```bash
uv run pytest 02_probe_gpt2 lab
uv run python 02_probe_gpt2/probe.py
uv run python 02_probe_gpt2/control.py   # after probe.py
```

The first run of `probe.py` downloads 14 MB of PIDS-Bench files and reuses
Stage 1's GPT-2 download (about 550 MB, fetched now if it is missing). It
computes the activations on the CPU and caches them in `02_probe_gpt2/data/`
(about 0.7 GB). The first run took 4.7 minutes on an Apple-silicon laptop CPU;
a run from the cache, like the one saved in `results/probes.json`, takes under
a minute. `control.py` builds its random model locally, so it downloads
nothing, and caches another 0.7 GB. No GPU is needed.

## Plan

- [x] Probe AUROC, TPR and FPR at the frozen 1% threshold, for every layer and both poolings, with family-bootstrap intervals.
- [x] Shuffled-label check: AUROC near 0.5 at every layer.
- [x] References at the same operating point: TF-IDF, and length alone.
- [x] Over-defense: FPR at T on the 808 public hard-benign prompts, overall and by source.
- [x] Obfuscation: AUROC and TPR at T within each of the seven obfuscation types.

## Next

- [x] The same probes on a randomly initialized GPT-2, to separate what GPT-2 learned from what any network of its shape preserves.
- [ ] Leave one source out of training and test on it, as Fomin (2026) did across datasets, to see how much the probes rely on where a prompt comes from.

## Limits

- GPT-2 small is not instruction-tuned. This stage measures how its hidden
  states encode injection-like text, not whether the model would follow an
  injection.
- The numbers are not comparable with the PIDS-Bench paper: the threshold rule
  (1% FPR on benign validation prompts), the training set (10,000 prompts) and
  the hard-benign set (808 of 1,472 prompts) all differ.
- There is no fine-tuned text detector here. PIDS-Bench does not publish
  per-prompt scores for its DeBERTa-v3 detector, and retraining it needs a GPU.
  TF-IDF is the text reference.
- The random-weights control uses one initialization (seed 0); another seed
  may move its numbers somewhat.
- Each detector has its own intervals; differences between detectors are not
  tested pairwise. The contrasts reported above are far larger than the
  intervals, but small gaps between neighbouring layers are not.
- Length is measured; other dataset artifacts are not. Many injections come
  from templates and many benign prompts from instruction datasets, so a probe
  could partly separate sources rather than intents. Fomin (2026) found such
  dataset shortcuts in activation probes for prompt attacks.

## Reading

- Alain and Bengio (2016). *Understanding intermediate layers using linear classifier probes.*
- Hewitt and Liang (2019). *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP.
- Belinkov (2022). *Probing Classifiers: Promises, Shortcomings, and Advances.* Computational Linguistics 48(1).
- Abdelnabi et al. (2025). *Get my drift? Catching LLM Task Drift with Activation Deltas.* IEEE SaTML. A linear probe on how a model's activations change after reading external text detects task drift, including prompt injections: the closest published setting to this stage.
- Fomin (2026). *When Benchmarks Lie: Evaluating Malicious Prompt Classifiers Under True Distribution Shift.* ICLR 2026 Workshop on Agents in the Wild. With each dataset held out in turn, the AUC of activation probes for prompt attacks falls 8 to 16.5 points below cross-validation.
- Sun et al. (2024). *Massive Activations in Large Language Models.* COLM. Why each prompt starts with `<|endoftext|>` here.
- Li and Liu (2024). *InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models.* arXiv:2410.22770. Over-defense measured on benign prompts that contain attack trigger words.
