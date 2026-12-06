# Stage 3: what fine-tuning moves

**Question.** When fine-tuning moves the hidden states, how much of the change
in benign scores is an offset, how much is a change of scale, and how much is
lost separation between the classes?

**Why it matters.** This is the mechanism behind the two-moment model in my TDSC
submission, rebuilt on a model small enough to inspect.

> Status: step 1, the fine-tuning, is built. Step 2, the decomposition, comes
> next.

## Setup

**Fine-tuning.** GPT-2 small with OpenAI's weights, fine-tuned with the LoRA
written out in `lora.py`. The settings copy the controlled fine-tunes of the
TDSC preprint: rank 16, alpha 32 and dropout 0.05 on the attention and MLP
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

## Code

| File | What it does |
| --- | --- |
| `lora.py` | LoRA written out: a frozen linear layer plus a trainable low-rank update, added to the attention and MLP projections of every block, and folded back into the weights after training. |
| `finetune.py` | Builds the two corpora, fine-tunes GPT-2 small with LoRA, and saves the adapters after 25, 100 and 400 steps and the losses in `results/finetune.json` and `figures/finetune.png`. |
| `test_lora.py`, `test_finetune.py` | Check that LoRA starts exactly at the original model, trains only its factors, keeps its function when merged, reloads from disk and leaves the embeddings alone; and that the fine-tuning corpus excludes every prompt the probes were fitted on, that padding does not change the loss, and that training lowers a held-out loss. |
| `decompose.py` (step 2) | The paired false-positive-rate ratio at the frozen threshold, the two-moment model, the mean score shift wᵀd, and the AUROC of a probe refit on the new hidden states. |

## Reproduce

```bash
uv run pytest 03_drift
uv run python 03_drift/finetune.py
```

No GPU and no new download: GPT-2 small, the PIDS-Bench files and Tiny
Shakespeare are reused from Stages 1 and 2. Peak memory is about 2.6 GB, and
the six adapters take about 60 MB in `03_drift/data/`, which git ignores.

## Plan

- [ ] Step 1: LoRA fine-tunes at 25, 100 and 400 steps on the two benign corpora, with held-out losses.
- [ ] Step 2: with the Stage 2 probes and threshold frozen, the paired false-positive-rate ratio, the TPR and the AUROC for every layer and dose.
- [ ] The two-moment model against the realised ratio, with error |log R − log R̂|, beside the translation-only model.
- [ ] A numerical check that the mean benign score shift equals wᵀd, to floating-point precision, and the cosine between w and d.
- [ ] The threshold re-set on stored benign prompts scored by the updated model.

## Reading

- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. The method section.
- My TDSC preprint (arXiv:2611.19216). Sections IV-C to IV-E and Table IV.
