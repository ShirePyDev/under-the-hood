# Stage 1: where a hidden state comes from

**Question.** What computation produces the hidden state that a probe reads?

**Answer.** The residual stream: every block reads it and adds its attention
and MLP outputs back into it. `model.py` writes GPT-2 out in plain PyTorch,
reproduces OpenAI's GPT-2 small to within 1.5 × 10⁻⁴ in the logits, and returns
the residual stream after every block.

**Why it matters.** My probes read the residual stream at one layer. I cannot
explain what an update moves until I can build what produces it.

## Results

### GPT-2 small, loaded into `model.py`

| Check | Result |
| --- | --- |
| Parameters | 124,439,808, as expected |
| Largest logit difference from Hugging Face's GPT-2 | 1.5 × 10⁻⁴ (tolerance 10⁻³) |
| Largest hidden-state difference, embeddings and all 12 blocks | 7.6 × 10⁻⁵ |
| Same predicted next token at every position | Yes, at all 17 tokens |

The test sentence is "A probe reads the residual stream, so first I build the
model that writes it." Differences of this size are float32 rounding: the two
implementations order the attention arithmetic differently. Hugging Face
applies the final LayerNorm to its last hidden state but not to the others, so
`check_gpt2.py` does the same before comparing. All numbers are in
[`results/gpt2_check.json`](results/gpt2_check.json).

### A character-level model trained from scratch

The same code with 4 layers, 4 heads and a 128-wide residual stream (809,856
parameters), trained for 2,000 steps on 64-character windows of Tiny
Shakespeare:

![Training and held-out loss over 2,000 steps](figures/loss.png)

- Held-out loss on the full last 10% of the text: **1.895** nats per character
  (training text: 1.760). A uniform guess over the 65 characters scores 4.17.
  nanoGPT's README reports 1.88 for the same model size and number of steps.
- Training took 40 seconds on the CPU of an Apple-silicon MacBook Air.
- The first lines of a 500-character sample (seed 0, temperature 1):

```text
thore his kind selt Wide a mear's youd I
Alst thancouse you for beare hath think
And Casenter in strate, your weake
You osend enforrence my fatted we wouth for mad,
Mergot your sconn shuzed
I car. So I fearfure in mily moon, he say,
```

At this size the model has learned spelling patterns, punctuation and line
structure, but not meaning. All numbers are in
[`results/train_char.json`](results/train_char.json).

## Code

| File | What it does |
| --- | --- |
| `model.py` | The GPT-2 architecture, written out: token and position embeddings, causal self-attention as explicit matrix products, an MLP with the tanh GELU, pre-LayerNorm blocks and a tied unembedding. `forward` returns the logits and the residual stream after every block. The same code loads OpenAI's GPT-2 small weights. |
| `prepare.py` | Downloads Tiny Shakespeare and checks its SHA-256. |
| `train.py` | Trains the 4-layer character-level model on a CPU, and saves the loss curve, the final losses and a text sample. |
| `check_gpt2.py` | Loads GPT-2 small into `model.py` and compares the logits, every hidden state and the predicted tokens with Hugging Face's GPT-2. |
| `logit_lens.py` | Reads GPT-2 small's residual stream after every block through its own final LayerNorm and unembedding, and draws the most likely next token at every layer and position. |
| `test_model.py`, `test_train.py`, `test_logit_lens.py` | Check the shapes, the causal mask, the weight tying, the parameter count and the match with Hugging Face's GPT-2 (random weights, no download); the data pipeline, the learning-rate schedule and a short training run; and the logit-lens readout. |

## Reproduce

```bash
uv run pytest 01_build_gpt
uv run python 01_build_gpt/prepare.py
uv run python 01_build_gpt/train.py
uv run python 01_build_gpt/check_gpt2.py
uv run python 01_build_gpt/logit_lens.py
```

`check_gpt2.py` downloads about 550 MB from Hugging Face the first time;
`logit_lens.py` reuses that download.

## Plan

- [x] A character-level model trained on Tiny Shakespeare reaches a held-out loss below 2.0.
- [x] `model.py` loads the GPT-2 small weights: 124,439,808 parameters, counting the position embeddings and the shared input/output embedding once.
- [x] On the same input, its logits match Hugging Face's GPT-2 to within 1e-3 in float32. GPT-2 uses the tanh approximation of GELU, so `model.py` must too.
- [ ] Logit lens: decode the residual stream after every block of GPT-2 small, to see at which layer the next token becomes readable.

## Reading

- Vaswani et al. (2017). *Attention Is All You Need.* Section 3.
- Phuong and Hutter (2022). *Formal Algorithms for Transformers.* Algorithms 4 to 6, 10 and 13.
- Karpathy, nanoGPT `model.py`, and the lecture *Let's build GPT: from scratch, in code, spelled out*.
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* The residual-stream sections.
