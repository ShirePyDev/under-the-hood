# Stage 1: where a hidden state comes from

**Question.** What computation produces the hidden state that a probe reads?

**Why it matters.** My probes read the residual stream at one layer. I cannot
explain what an update moves until I can build what produces it.

## Read first

- Vaswani et al. (2017). *Attention Is All You Need.* Section 3.
- Phuong and Hutter (2022). *Formal Algorithms for Transformers.* Algorithms 4 to 6, 10 and 13.
- Karpathy, nanoGPT `model.py`, and the lecture *Let's build GPT: from scratch, in code, spelled out*.
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* The residual-stream sections.

## What I write

`model.py` (embeddings, causal self-attention, MLP, LayerNorm, block, GPT) and
the training loop in `train.py`. Data preparation is a separate helper.
Add the libraries when the stage starts: `uv add torch transformers`.

## Done when

- [ ] A character-level model trained on Tiny Shakespeare reaches a validation loss below 2.0. (nanoGPT's README reports 1.88 for its small CPU configuration.)
- [ ] My `model.py` loads the GPT-2 small weights: 124,439,808 parameters, counting the position embeddings and the shared input/output embedding once.
- [ ] On the same input, my logits match Hugging Face's GPT-2 to within 1e-3 in float32. GPT-2 uses the tanh approximation of GELU, so mine must too.
- [ ] One paragraph in `explain.md`.
