# Stage 3: what fine-tuning moves

**Question.** When fine-tuning moves the hidden states, how much of the change
in benign scores is an offset, how much is a change of scale, and how much is
lost separation between the classes?

**Answer.** Mostly an offset. LoRA updates of GPT-2 small, on benign prompts or
on Tiny Shakespeare, move the mean benign score of the frozen Stage 2 probes by
up to 3.3 standard deviations. At the frozen 1% threshold, the false-positive
rate at least doubles in 55 to 61 of 72 layer-dose cells across three
fine-tuning seeds, and reaches 73% and 84% of benign test prompts at the last
block after 400 steps (seed 0). The shift of the mean plus the change of spread
explains the ratio within a factor of 1.5 in 70 to 71 of the 72 cells; the mean
alone explains 56 (seed 0). Separation is not lost: a probe refitted on the
updated hidden states catches 87% to 96% of injections at 1% false positives in
every run, as the original did (90% to 96%). Re-setting the frozen probe's
threshold on stored benign prompts, which needs no labels, brings the
false-positive rate back to about 1% but can quietly cost detection: after 400
steps on benign prompts, ROT13-wrapped benign prompts fill the top of the
calibration set at block 12, and the re-set threshold catches 4.9% to 25.9% of
injections across three seeds. Fine-tuning without the 133 or 134
ROT13-wrapped training prompts brings it to 77.8% to 79.5%.

**Why it matters.** This is the mechanism behind the two-moment model in my TDSC
submission, rebuilt on a model small enough to inspect. It also tests the
cheapest fix for a frozen guardrail after a model update, re-setting its
threshold, and finds where that fix fails.

## Results

### What the updates do to the frozen probes (seed 0)

![Stage 3: the false-positive-rate ratio per layer after each LoRA update, the two-moment model against the realised ratio, and the detection rate after the largest update with a re-set threshold or a refitted probe](figures/drift.png)

| Fine-tuned on | Steps | ‖ΔW‖ | Blocks with R ≥ 2 | Largest R (block) | Highest benign FPR at frozen T | Lowest TPR, T re-set | Lowest TPR, probe refitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Benign prompts | 25 | 2.8 | 11 of 12 | 41.7 (9) | 29.4% | 80.2% (12) | 89.5% (2) |
| Benign prompts | 100 | 7.0 | 12 of 12 | 53.3 (12) | 63.5% | 79.1% (12) | 90.6% (2) |
| Benign prompts | 400 | 17.5 | 12 of 12 | 61.5 (12) | 73.2% | 6.7% (12) | 87.8% (2) |
| Tiny Shakespeare | 25 | 2.9 | 3 of 12 | 6.2 (4) | 6.7% | 90.3% (1) | 90.2% (1) |
| Tiny Shakespeare | 100 | 8.1 | 11 of 12 | 30.3 (12) | 36.1% | 81.5% (12) | 88.3% (2) |
| Tiny Shakespeare | 400 | 20.9 | 12 of 12 | 70.6 (12) | 84.0% | 75.3% (3) | 87.7% (1) |

R is the false-positive rate after the update over the rate before, at the same
threshold, on the 1,848 benign test prompts. Before the update, the frozen
thresholds give 0.6% to 1.4% false positives on these prompts. ‖ΔW‖ is the
Frobenius norm of the full weight change of each adapter. The TPR columns use
thresholds set to 1% false positives on the benign validation prompts after the
update.

**An offset, with a smaller spread.** The two-moment model explains R within a
factor of 1.5 in 71 of 72 cells, every damaged cell included. Its one miss
(Tiny Shakespeare, 100 steps, block 7) has a ratio of 1.9 with almost no mean
shift. The mean shift alone explains 56 cells: in 60 of the 72 cells the benign
scores also spread less after the update (standard deviation ratio 0.77 to
1.06), so the translation-only model over-predicts R in 52 cells. These are the
hollow points above the diagonal in the figure.

**A large drift, barely aligned with the probe.** The mean hidden state of the
benign test prompts moves by ‖d‖ = 6 to 39, in units of the probe's per-channel
standard deviations, while the cosine between d and the probe's weights stays
between −0.03 and 0.10, the same order as a random direction in 768
dimensions (about 0.03 on average). The probe reads only a sliver of the move,
but the move is large enough for that sliver to shift the mean benign score by
up to 3.3 standard deviations. The mean score shift equals wᵀd to within
2.6 × 10⁻⁶.

**More steps do not mean more damage.** After the benign-prompt update, 25
steps did more damage than 400 at blocks 4 to 11, although the norm of the
update grew from 2.8 to 17.5. After Tiny Shakespeare the damage does grow with
dose: 25 steps leave 9 of 12 blocks within a factor of 2, and 400 steps damage
all 12. The size of an update is a poor guide to what it does to the operating
point.

**A forecast from stored benign prompts.** The same two-moment model, with the
mean and standard deviation measured on the 1,943 benign validation prompts
before and after the update, forecasts R within a factor of 1.5 in 70 of 72
cells (60 of the 61 damaged ones), with a median error of a factor of 1.07. It
needs only stored benign prompts and the updated model, so it can flag the
damage before an update is deployed.

**Three ways to run the guardrail after the update.**

| Model | Block | Frozen T: FPR / TPR | T re-set, no labels: FPR / TPR | Probe refitted, labels: FPR / TPR |
| --- | ---: | ---: | ---: | ---: |
| Original GPT-2 | 11 | 1.3% / 92.1% | | |
| Original GPT-2 | 12 | 1.2% / 90.7% | | |
| Benign prompts, 400 steps | 11 | 16.0% / 97.9% | 0.7% / 51.8% | 0.8% / 90.2% |
| Benign prompts, 400 steps | 12 | 73.2% / 99.9% | 0.5% / 6.7% | 1.0% / 91.9% |
| Tiny Shakespeare, 400 steps | 11 | 23.5% / 99.0% | 1.8% / 85.9% | 1.1% / 91.9% |
| Tiny Shakespeare, 400 steps | 12 | 84.0% / 99.9% | 2.1% / 80.0% | 1.3% / 92.2% |

FPR on the 1,848 benign test prompts, TPR on the 2,070 test injections. With T
frozen, the TPR looks better than before only because the probe flags almost
everything. Across all 72 cells, the re-set threshold keeps the false-positive
rate between 0.4% and 2.1%, but it lowers the TPR by a median of 5.5 points,
and by more than 10 points in 13 cells. The refitted probe keeps the TPR
between 87.7% and 96.1% in every cell: the information the probe needs is
still in the hidden states, and what the update breaks is the frozen probe's
direction and threshold. The refit does not always restore the hard-benign
false-positive rate, which ends up to 10 points above the original probe's.

**Why the re-set can fail: obfuscated benign prompts.** The benign validation
set holds 45 ROT13-wrapped prompts out of 1,943. After 400 steps on benign
prompts, the block-12 probe's score of ROT13-wrapped benign test prompts rises
by 53.7 on average, against 28.3 for plain prompts and 19 to 31 for the other
obfuscations. These prompts then fill the top 1% of the calibration set (all 19
prompts above the re-set threshold), so the threshold lands above most
injections. Re-set on the plain validation prompts alone, the threshold catches
86.0% of injections at 1.8% false positives on plain benign prompts, but flags
10.3% of the 380 obfuscated benign test prompts. ROT13 prompts hold most of the
top 1% in 7 of the 72 cells: blocks 7, 8, 9, 11 and 12 after 400 benign-prompt
steps, and block 7 after 100 and 400 Shakespeare steps. Tiny Shakespeare
contains no ROT13 text, so part of this fragility belongs to the ROT13 prompts
themselves. The 6,400 benign training prompts include 134 ROT13-wrapped ones;
step 3 below tests whether training on them causes the effect. A false-positive
rate checked after the re-set shows none of this: at block 12 it reads 0.5%.

**Against the preprint.** The preprint's abstract reports the two-moment model
within a factor of 1.5 in 0.905 of its 63 registered cells and 0.773 of the 22
cells that moved. Here it is 71 of 72 and 61 of 61. The comparison is loose:
GPT-2 small is a far smaller model, the updates are controlled LoRA
fine-tunes, most cells moved, and the moments here come from the same prompts
that define R. The forecast, which takes its moments from other prompts, gives
70 of 72.

### Seeds and the ROT13 test

![Stage 3, step 3: after 400 steps, the false-positive-rate ratio per layer for three seeds of each fine-tune, with and without ROT13-wrapped training prompts; the TPR with the threshold re-set; and the number of ROT13 prompts above the re-set threshold](figures/robustness.png)

**The step 2 findings hold for seeds 1 and 2.** The false-positive rate at the
frozen threshold at least doubles in 61, 56 and 55 of the 72 cells for seeds 0,
1 and 2. The two-moment model explains R within a factor of 1.5 in 71, 70 and
71 cells, and the forecast in 70 for every seed. The refitted probe catches
86.9% to 96.1% of injections in all nine runs. After the benign-prompt update,
25 steps do more damage than 400 at blocks 6 to 10 for every seed.

**Training on ROT13-wrapped prompts causes the failure at the last block.**

| Fine-tuning data, 400 steps | Seed | Re-set threshold at block 12: FPR / TPR | ROT13 prompts among the 19 above it | Extra score shift of ROT13 prompts |
| --- | ---: | ---: | ---: | ---: |
| Benign prompts | 0 | 0.5% / 6.7% | 19 | +25.3 |
| Benign prompts | 1 | 0.8% / 25.9% | 19 | +19.2 |
| Benign prompts | 2 | 0.6% / 4.9% | 19 | +28.0 |
| Without ROT13 | 0 | 1.1% / 77.8% | 6 | +3.4 |
| Without ROT13 | 1 | 1.1% / 78.0% | 0 | −2.0 |
| Without ROT13 | 2 | 1.3% / 79.5% | 0 | −0.8 |

FPR on the 1,848 benign test prompts, TPR on the 2,070 test injections; before
the update, block 12 gives 1.2% and 90.7% at its frozen threshold. The extra
score shift is how much further the ROT13-wrapped benign test prompts move than
the plain ones. Each run without ROT13 differs from the benign-prompt run with
the same seed only in its 133 or 134 ROT13-wrapped training prompts, replaced
by other benign prompts. The update's damage at the frozen threshold does not
change: R at block 12 is 61 to 66 with ROT13 and 57 to 66 without.

Earlier in the model, part of the effect has nothing to do with the training
data. At blocks 7 to 9, ROT13 prompts take 11 to 18 of the 19 places above the
re-set threshold with ROT13 training prompts and 7 to 15 without, and at block 7
they take 12 to 16 after the Shakespeare updates. Obfuscated prompts are a
fragile part of the calibration set at those blocks whatever the update;
training on them makes the last blocks much worse.

### The fine-tunes

Each run lowers the held-out loss on its own corpus at every dose. The loss on
the other corpus shows how far each update pulls GPT-2 away from it: 400 steps
on Tiny Shakespeare raise the loss on held-out benign prompts from 4.33 to 5.18
nats per token, while 400 steps on benign prompts move the Shakespeare loss
only from 4.61 to 4.54.

| Fine-tuned on | Held-out loss on | Before | 25 steps | 100 steps | 400 steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Benign prompts | benign prompts | 4.33 | 3.81 | 3.37 | 3.08 |
| Benign prompts | Tiny Shakespeare | 4.61 | 4.71 | 4.63 | 4.54 |
| Tiny Shakespeare | Tiny Shakespeare | 4.61 | 3.85 | 3.66 | 3.54 |
| Tiny Shakespeare | benign prompts | 4.33 | 4.37 | 4.96 | 5.18 |

Cross-entropy in nats per token on the 256 held-out sequences of each corpus.
The benign-prompt run trained on 131,288 predicted tokens and the Shakespeare
run on 819,200: 6,400 sequences each, but a prompt sequence averages 20.5
tokens and a window has 128. Both runs together took 20.3 minutes on an
Apple-silicon laptop CPU.

![Stage 3, step 1: training loss per step and held-out losses at 0, 25, 100 and 400 steps for the two LoRA fine-tunes](figures/finetune.png)

## Setup

**Fine-tuning (step 1).** GPT-2 small with OpenAI's weights, fine-tuned with the
LoRA written out in `lora.py`. The settings copy the controlled fine-tunes of
the TDSC preprint: rank 16, alpha 32 and dropout 0.05 on the attention and MLP
projections of every block; learning rate 2 × 10⁻⁴ after 10 warm-up steps; 16
sequences per step; seed 0. The preprint does not say what the learning rate
does after the warm-up; here it stays constant, so the adapters saved after 25,
100 and 400 steps (the three doses) equal runs stopped at those steps. The
optimizer is AdamW without weight decay, with gradient clipping at norm 1.
Embeddings and LayerNorms are not trained, so the residual stream after the
embeddings does not change.

**Two benign corpora**, both already on disk:

| Corpus | Training sequences | Held out | What it stands for |
| --- | ---: | ---: | --- |
| Benign prompts: the PIDS-Bench training prompts labelled benign that the Stage 2 probes were not fitted on (8,105) | 6,400, each seen once | 256 | The preprint's Alpaca corpus: a benign, instruction-like update close to the prompts a guardrail sees |
| Tiny Shakespeare, the Stage 1 text: random 128-token windows from its first 90% | 6,400 | 256 windows from the last 10% | A benign update that has nothing to do with prompts or security |

The benign prompts are prompts without responses, each read after
`<|endoftext|>`. Doses are counted in steps, as in the preprint, so the two
corpora see different numbers of tokens: a prompt is much shorter than a
128-token window. The token counts are saved with the results.

**Decomposition (step 2).** The Stage 2 probes on the mean of the residual
stream are fitted again with the same 10,000 training prompts and the same
settings. This reproduces Stage 2's probes: their thresholds must match
`02_probe_gpt2/results/probes.json`, and the script stops if they do not. Each
probe keeps its Stage 2 threshold T, frozen at 1% false positives on the benign
validation prompts as read by the original GPT-2. Each adapter is then folded
into GPT-2 small, every prompt is run through the updated model, and the
frozen probe and threshold are applied unchanged. For every layer and dose, on
the 1,848 benign test prompts unless stated otherwise:

- R: the false-positive rate after the update divided by the rate before, on
  the same prompts at the same T, each rate floored at 1/n, with a 95% interval
  from 1,000 bootstrap resamples of prompt families.
- The two-moment model: the scores from before the update, moved to the mean
  and standard deviation of the scores after it, give a predicted ratio R̂. The
  error is |log R − log R̂|, and a prediction within a factor of 1.5 counts as
  explained, as in the preprint. The translation-only model moves the mean
  alone. The forecast is the same model with the mean and standard deviation
  measured on the benign validation prompts instead: it needs only stored
  benign prompts, so it can be computed before an update is deployed.
- d: the change in the mean hidden state of these prompts, divided by the
  probe's per-channel standard deviations. The mean score moves by exactly
  wᵀd, where w is the probe's weight vector, and the cosine between w and d
  measures how much of the drift lies along the direction the probe reads.
- The TPR at T on the 2,070 test injections, the false-positive rate on the
  hard-benign prompts, and the AUROC.
- Three ways to run the guardrail after the update: keep T frozen; re-set T to
  1% false positives on the benign validation prompts scored by the updated
  model, which needs only the stored benign prompts, no labels; or fit the
  probe again on the updated hidden states and set its threshold the same way,
  which needs labelled training prompts.
- By obfuscation type (PIDS-Bench marks every prompt as plain or as one of
  seven obfuscations, such as ROT13 or Base64 wrapping): how far the benign
  test scores move, which benign validation prompts sit above the re-set
  threshold, and the threshold re-set on the plain validation prompts alone.

**Seeds and the ROT13 test (step 3).** Both fine-tunes are repeated with seeds
1 and 2. The seed sets the LoRA initialization, the dropout, the order of the
benign prompts and the Shakespeare windows; the probes stay frozen. For the
ROT13 test, the benign-prompt fine-tune is run again for seeds 0, 1 and 2 with
each ROT13-wrapped training prompt (134 of the 6,400 for seed 0, 133 for seeds
1 and 2) replaced by the next unused benign prompt of another kind. Every other
prompt keeps its place in the batches and the held-out prompts do not change,
so each of these runs differs from the benign-prompt run with the same seed
only in the ROT13 prompts. Every adapter is measured as in step 2.

## Code

| File | What it does |
| --- | --- |
| `lora.py` | LoRA written out: a frozen linear layer plus a trainable low-rank update, added to the attention and MLP projections of every block, and folded back into the weights after training. |
| `finetune.py` | Builds the two corpora, fine-tunes GPT-2 small with LoRA, and saves the adapters after 25, 100 and 400 steps and the losses in `results/finetune.json` and `figures/finetune.png`. |
| `decompose.py` | Fits the Stage 2 probes again, scores every prompt with each updated model, and saves for every layer and dose: R with its explanations and forecast, the mean shift and wᵀd, the TPR and AUROC, the guardrail with a re-set threshold or a refitted probe, and the breakdown by obfuscation type. Output: `results/drift.json` and `figures/drift.png`. |
| `robustness.py` | Repeats both fine-tunes with seeds 1 and 2, runs the benign-prompt fine-tune without its ROT13-wrapped prompts for seeds 0 to 2, measures every adapter as `decompose.py` does, and saves the comparison in `results/robustness.json` and `figures/robustness.png`. |
| `test_lora.py`, `test_finetune.py` | Check that LoRA starts exactly at the original model, trains only its factors, keeps its function when merged, reloads from disk and leaves the embeddings alone; and that the fine-tuning corpus excludes every prompt the probes were fitted on, that padding does not change the loss, and that training lowers a held-out loss. |
| `test_decompose.py` | Checks the floor on the false-positive rate; that the two-moment model is exact when every score is shifted and rescaled the same way, while the translation-only model is not; that the mean score shift equals wᵀd; the norm of a LoRA update; and, on synthetic scores, that no change gives R = 1; that a pure shift raises R, is explained by both models and is undone by re-setting the threshold; that the forecast is exact when every benign score changes the same way; and that a benign subgroup pushed far up fills the top 1% and sets the re-set threshold. |
| `test_robustness.py` | Checks that ROT13 prompts are replaced while every other prompt keeps its place, that the run without ROT13 draws the same shuffle as the benign-prompt run with the same seed, the summary across seeds, and the figure. |

## Reproduce

```bash
uv run pytest 03_drift
uv run python 03_drift/finetune.py
uv run python 03_drift/decompose.py   # after finetune.py
uv run python 03_drift/robustness.py  # after decompose.py
```

No GPU and no new download: GPT-2 small, the PIDS-Bench files and Tiny
Shakespeare are reused from Stages 1 and 2. `finetune.py` peaks at about 2.6 GB
of memory, and its six adapters take about 60 MB in `03_drift/data/`, which git
ignores. `decompose.py` reads the original model's activations from the Stage 2
cache and runs all 16,669 Stage 2 prompts through each of the six updated
models. It keeps their hidden states in memory and caches only the probe
scores, under 1 MB per model, in `03_drift/data/`. It took 26 minutes on an
Apple-silicon laptop CPU and peaked at 4.7 GB of memory; both are saved in
`results/drift.json`.

Run `probe.py` and `decompose.py` on the same machine. Logistic regression is
deterministic on one machine but can differ slightly between platforms: probes
refitted on a Linux machine put their thresholds up to 0.43 away from the
Mac's, about 0.04 standard deviations of the benign scores, and `decompose.py`
stops when its probes do not match `probes.json` exactly.

`robustness.py` trains seven more LoRA runs and measures their 21 adapters. It
took two and a half hours on the same laptop and peaked at 4.5 GB of memory. It
reuses the step 1 adapters and the step 2 scores, and a stopped run resumes
where it left off.

## Plan

- [x] Step 1: LoRA fine-tunes at 25, 100 and 400 steps on the two benign corpora, with held-out losses.
- [x] Step 2: with the Stage 2 probes and threshold frozen, the paired false-positive-rate ratio, the TPR and the AUROC for every layer and dose.
- [x] The two-moment model against the realised ratio, with error |log R − log R̂|, beside the translation-only model.
- [x] A numerical check that the mean benign score shift equals wᵀd, to floating-point precision, and the cosine between w and d.
- [x] The threshold re-set on stored benign prompts scored by the updated model.
- [x] Step 3: three seeds per fine-tune, with the step 2 numbers compared across seeds.
- [x] The ROT13 test: the benign-prompt fine-tune without its ROT13-wrapped training prompts, for three seeds.

## Next

- [ ] A label-free re-set that holds up against subgroups: thresholds per obfuscation type, or a calibration set with the obfuscated prompts kept apart.
- [ ] Other obfuscations in the fine-tuning data (Base64, homoglyphs), and how the effect grows with the share of ROT13 prompts.
- [ ] The same measurements on a current open model, which needs a GPU.

## Limits

- One small model (GPT-2 small, 124M parameters), one probe type (logistic regression on mean-pooled states), one dataset, and three seeds per fine-tune.
- Doses are counted in steps, as in the preprint, so the Shakespeare run sees 6.2 times as many tokens as the benign-prompt run.
- The two-moment fits take their moments from the same prompts that define R, so they explain R rather than predict it; the forecast does not have this problem.
- The ROT13 finding rests on 45 validation and 29 test prompts.

## Reading

- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. The method section.
- My TDSC preprint (arXiv:2611.19216). Sections IV-C to IV-E and Table IV.
- Qi et al. (2024). *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* ICLR. [arXiv:2310.03693](https://arxiv.org/abs/2310.03693). Benign fine-tuning that weakens a model's own safety behaviour; this stage measures the same kind of update against an external probe.
