# Stage 3: what fine-tuning moves

**Question.** When fine-tuning moves the hidden states, how much of the change
in benign scores is an offset, how much is a change of scale, and how much is
lost separation between the classes?

**Why it matters.** This is the mechanism behind the two-moment model in my TDSC
submission, rebuilt on a model small enough to inspect.

## Reading

- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. The method section.
- My TDSC preprint (arXiv:2611.19216). Sections IV-C to IV-E and Table IV.

## Code (planned)

- `decompose.py`: the paired false-positive-rate ratio at the frozen threshold,
  the two-moment model, the mean score shift wᵀd, and the AUROC of a probe refit
  on the new hidden states.
- `finetune.py`: the fine-tuning runs.

## Plan

- [ ] Three fine-tuning doses (for example 25, 100 and 400 steps) on one benign corpus, with the probe and threshold frozen from Stage 2.
- [ ] Paired ratio and AUROC for every layer and dose.
- [ ] The two-moment model against the realised ratio, with error |log R − log R̂|.
- [ ] A numerical check that the mean benign score shift equals wᵀd, to floating-point precision.
