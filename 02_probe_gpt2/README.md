# Stage 2: what a probe reads

**Question.** Which layers of GPT-2 small linearly separate prompt injections
from benign prompts, and does a probe read more than a prompt's wording and
length?

**Why it matters.** In PIDS-Bench, a fine-tuned text detector flagged about one
in three security-related benign prompts. A probe on hidden states could learn
the same shortcut. This stage measures whether it does, at a frozen operating
point rather than by AUROC alone.

> Status: the code and tests are done. Results follow the first full run.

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
| Hard-benign | 808 | 0 | False positives on benign prompts built to resemble attacks. |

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
the pooled tokens. A prompt longer than 1,023 tokens keeps its first 1,023;
the number of such prompts is saved with the results.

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
  the test prompts with an AUROC of 0.90. A probe can read length too: GPT-2's
  position embeddings encode it.
- **Shuffled labels.** Each probe refitted on permuted training labels. Its
  AUROC should be near 0.5 at every layer. This is a sanity check, not Hewitt
  and Liang's control task, which gives each word type a random label.

## Code

| File | What it does |
| --- | --- |
| `pids_data.py` | Downloads the four PIDS-Bench files at the pinned commit, checks their SHA-256, loads them as columns and draws the stratified training subset. |
| `activations.py` | Runs Stage 1's GPT-2 small over every prompt in length-sorted, right-padded batches and pools the residual stream after every block. Caches the result on disk, keyed by a hash of the texts. |
| `probe.py` | Fits the probes and the references, freezes T, measures the test and hard-benign prompts, bootstraps the intervals, and saves `results/probes.json` and `figures/layers.png`. |
| `test_pids_data.py`, `test_activations.py`, `test_probe.py` | Check the data loading and subsampling; that batched, padded pooling equals running one prompt at a time, and that the cache is reused only for the same texts; and the family bootstrap, the operating point against Gaussian formulas, and the figure. No download is needed. |

## Reproduce

```bash
uv run pytest 02_probe_gpt2 lab
uv run python 02_probe_gpt2/probe.py
```

The first run downloads 14 MB of PIDS-Bench files and reuses Stage 1's GPT-2
download (about 550 MB, fetched now if it is missing). It computes the
activations on the CPU and caches them in `02_probe_gpt2/data/` (about
0.7 GB); later runs reuse the cache. No GPU is needed.

## Plan

- [ ] Probe AUROC, TPR and FPR at the frozen 1% threshold, for every layer and both poolings, with family-bootstrap intervals.
- [ ] Shuffled-label check: AUROC near 0.5 at every layer.
- [ ] References at the same operating point: TF-IDF, and length alone.
- [ ] Over-defense: FPR at T on the 808 public hard-benign prompts, overall and by source.
- [ ] Obfuscation: AUROC and TPR at T within each of the seven obfuscation types.
- [ ] If a probe beats TF-IDF: the same probes on a randomly initialized GPT-2, to separate what GPT-2 learned from what any network of its shape preserves.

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
