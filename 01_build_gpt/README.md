# Stage 1: where a hidden state comes from

**Question.** What computation produces the hidden state that a probe reads?

**Why it matters.** My probes read the residual stream at one layer. I cannot
explain what an update moves until I can build what produces it.

## Results

Added after the first run, from `results/` and `figures/`.

## Code

| File | What it does |
| --- | --- |
| `model.py` | The GPT-2 architecture, written out: token and position embeddings, causal self-attention as explicit matrix products, an MLP with the tanh GELU, pre-LayerNorm blocks and a tied unembedding. `forward` returns the logits and the residual stream after every block. The same code loads OpenAI's GPT-2 small weights. |
| `prepare.py` | Downloads Tiny Shakespeare and checks its SHA-256. |
| `train.py` | Trains a 4-layer character-level model (about 0.8M parameters) on a CPU, and saves the loss curve, the final losses and a text sample. |
| `check_gpt2.py` | Loads GPT-2 small into `model.py` and compares the logits, every hidden state and the predicted tokens with Hugging Face's GPT-2. |
| `test_model.py`, `test_train.py` | Check the shapes, the causal mask, the weight tying, the parameter count and the match with Hugging Face's GPT-2 (random weights, no download), then the data pipeline, the learning-rate schedule and a short training run. |

## Reproduce

```bash
uv run pytest 01_build_gpt
uv run python 01_build_gpt/prepare.py
uv run python 01_build_gpt/train.py
uv run python 01_build_gpt/check_gpt2.py
```

`train.py` takes a few minutes on a laptop CPU. `check_gpt2.py` downloads about
550 MB from Hugging Face the first time.

## Plan

- [ ] A character-level model trained on Tiny Shakespeare reaches a held-out loss below 2.0. (nanoGPT's README reports 1.88 for its small CPU configuration.)
- [ ] `model.py` loads the GPT-2 small weights: 124,439,808 parameters, counting the position embeddings and the shared input/output embedding once.
- [ ] On the same input, its logits match Hugging Face's GPT-2 to within 1e-3 in float32. GPT-2 uses the tanh approximation of GELU, so `model.py` must too.
- [ ] Logit lens: decode the residual stream after every block of GPT-2 small, to see at which layer the next token becomes readable.

## Reading

- Vaswani et al. (2017). *Attention Is All You Need.* Section 3.
- Phuong and Hutter (2022). *Formal Algorithms for Transformers.* Algorithms 4 to 6, 10 and 13.
- Karpathy, nanoGPT `model.py`, and the lecture *Let's build GPT: from scratch, in code, spelled out*.
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* The residual-stream sections.
