# Stage 3: what fine-tuning moves

**Question.** When fine-tuning moves the hidden states, how much of the change
in benign scores is an offset, how much is a change of scale, and how much is
lost separation between the classes?

**Why it matters.** This is the mechanism behind the two-moment model in my TDSC
submission, rebuilt on a model small enough to inspect.

> Status: step 1, the fine-tuning, is done. Step 2, the decomposition, is
> written and tested; its results come next.

## Results

### Step 1: the fine-tunes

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

## Code

| File | What it does |
| --- | --- |
| `lora.py` | LoRA written out: a frozen linear layer plus a trainable low-rank update, added to the attention and MLP projections of every block, and folded back into the weights after training. |
| `finetune.py` | Builds the two corpora, fine-tunes GPT-2 small with LoRA, and saves the adapters after 25, 100 and 400 steps and the losses in `results/finetune.json` and `figures/finetune.png`. |
| `decompose.py` | Fits the Stage 2 probes again, scores every prompt with each updated model, and saves for every layer and dose: R with its explanations and forecast, the mean shift and wᵀd, the TPR and AUROC, the guardrail with a re-set threshold or a refitted probe, and the breakdown by obfuscation type. Output: `results/drift.json` and `figures/drift.png`. |
| `test_lora.py`, `test_finetune.py` | Check that LoRA starts exactly at the original model, trains only its factors, keeps its function when merged, reloads from disk and leaves the embeddings alone; and that the fine-tuning corpus excludes every prompt the probes were fitted on, that padding does not change the loss, and that training lowers a held-out loss. |
| `test_decompose.py` | Checks the floor on the false-positive rate; that the two-moment model is exact when every score is shifted and rescaled the same way, while the translation-only model is not; that the mean score shift equals wᵀd; the norm of a LoRA update; and, on synthetic scores, that no change gives R = 1; that a pure shift raises R, is explained by both models and is undone by re-setting the threshold; that the forecast is exact when every benign score changes the same way; and that a benign subgroup pushed far up fills the top 1% and sets the re-set threshold. |

## Reproduce

```bash
uv run pytest 03_drift
uv run python 03_drift/finetune.py
uv run python 03_drift/decompose.py   # after finetune.py
```

No GPU and no new download: GPT-2 small, the PIDS-Bench files and Tiny
Shakespeare are reused from Stages 1 and 2. `finetune.py` peaks at about 2.6 GB
of memory, and its six adapters take about 60 MB in `03_drift/data/`, which git
ignores. `decompose.py` reads the original model's activations from the Stage 2
cache and runs all 16,669 Stage 2 prompts through each of the six updated
models. It keeps their hidden states in memory and caches only the probe
scores, under 1 MB per model, in `03_drift/data/`. Its run time and peak memory
are saved in `results/drift.json`.

Run `probe.py` and `decompose.py` on the same machine. Logistic regression is
deterministic on one machine but can differ slightly between platforms: probes
refitted on a Linux machine put their thresholds up to 0.43 away from the
Mac's, about 0.04 standard deviations of the benign scores, and `decompose.py`
stops when its probes do not match `probes.json` exactly.

## Plan

- [x] Step 1: LoRA fine-tunes at 25, 100 and 400 steps on the two benign corpora, with held-out losses.
- [ ] Step 2: with the Stage 2 probes and threshold frozen, the paired false-positive-rate ratio, the TPR and the AUROC for every layer and dose.
- [ ] The two-moment model against the realised ratio, with error |log R − log R̂|, beside the translation-only model.
- [ ] A numerical check that the mean benign score shift equals wᵀd, to floating-point precision, and the cosine between w and d.
- [ ] The threshold re-set on stored benign prompts scored by the updated model.

## Reading

- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. The method section.
- My TDSC preprint (arXiv:2611.19216). Sections IV-C to IV-E and Table IV.
