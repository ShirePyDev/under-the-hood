"""A GPT-2 style transformer, written out in full.

The same code builds the small character-level model trained by `train.py` and
holds the 124M-parameter GPT-2 small weights released by OpenAI. Attention is
written as explicit matrix products rather than a fused kernel, so every
intermediate value can be inspected, and `forward` returns the residual stream
after every block: the hidden states that an activation probe reads.

Shapes: B = batch size, T = sequence length, C = n_embd (the width of the
residual stream), H = n_head, V = vocab_size.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

GPT2_NAME = "openai-community/gpt2"  # GPT-2 small on Hugging Face

# Hugging Face stores these four matrices as Conv1D weights of shape (in, out);
# nn.Linear expects (out, in), so they are transposed when loading.
_TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


@dataclass
class GPTConfig:
    vocab_size: int = 50257  # GPT-2's byte-pair vocabulary
    block_size: int = 1024  # longest sequence the position embedding covers
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # queries, keys and values in one matrix
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)  # mixes the heads back into the residual stream
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)  # True where a query may look

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)  # each (B, T, C)
        # Split the channels into H heads: (B, T, C) -> (B, H, T, C // H).
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))  # (B, H, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # no looking at later tokens
        weights = self.drop(F.softmax(scores, dim=-1))  # each row sums to 1
        y = (weights @ v).transpose(1, 2).reshape(B, T, C)  # weighted values, heads side by side again
        return self.drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))  # GPT-2 uses the tanh GELU


class Block(nn.Module):
    """Pre-LayerNorm transformer block: each sub-layer reads the residual stream and adds to it."""

    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token embedding
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # position embedding
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # tied: one matrix embeds and unembeds tokens
        self.apply(_init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):  # GPT-2 scales the residual projections down
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def forward(self, idx, targets=None):
        """Run the model on token ids idx of shape (B, T).

        Returns (logits, loss, hidden):
        - logits: (B, T, V), the scores for the next token at every position;
        - loss: mean cross-entropy against targets (B, T), or None without targets;
        - hidden: n_layer + 1 tensors of shape (B, T, C), the residual stream
          after the embeddings and after each block. The final LayerNorm is not
          applied to hidden[-1].
        """
        hidden = self.residual_stream(idx)
        logits = self.lm_head(self.ln_f(hidden[-1]))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss, hidden

    def residual_stream(self, idx):
        """The residual stream for token ids idx (B, T), without computing logits.

        Returns n_layer + 1 tensors of shape (B, T, C): after the embeddings and
        after each block. The final LayerNorm is not applied.
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence of {T} tokens is longer than block_size {self.cfg.block_size}"
        positions = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(positions))
        hidden = [x]
        for block in self.h:
            x = block(x)
            hidden.append(x)
        return hidden

    def num_params(self):
        """Number of parameters, with the tied embedding matrix counted once."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, generator=None):
        """Append max_new_tokens sampled tokens to idx (B, T) and return the longer sequence."""
        for _ in range(max_new_tokens):
            logits, _, _ = self(idx[:, -self.cfg.block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1, generator=generator)], dim=1)
        return idx

    @classmethod
    def from_pretrained(cls, name=GPT2_NAME):
        """GPT-2 small with OpenAI's released weights, downloaded through Hugging Face."""
        from transformers import GPT2LMHeadModel  # needed only here

        return from_hf(GPT2LMHeadModel.from_pretrained(name))


def _init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def load_hf_state_dict(model, hf_state):
    """Copy the weights of a Hugging Face GPT2LMHeadModel state dict into model."""
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name == "lm_head.weight":
                continue  # the same tensor as wte.weight
            source = hf_state["transformer." + name]
            if name.endswith(_TRANSPOSED):
                source = source.t()
            assert source.shape == tensor.shape, f"{name}: {tuple(source.shape)} != {tuple(tensor.shape)}"
            tensor.copy_(source)


def from_hf(hf_model):
    """Build a GPT with the configuration and weights of a Hugging Face GPT2LMHeadModel."""
    c = hf_model.config
    assert c.activation_function == "gelu_new", "GPT-2 uses the tanh approximation of GELU"
    assert c.layer_norm_epsilon == 1e-5, "nn.LayerNorm here uses eps = 1e-5"
    cfg = GPTConfig(vocab_size=c.vocab_size, block_size=c.n_positions, n_layer=c.n_layer, n_head=c.n_head,
                    n_embd=c.n_embd)
    model = GPT(cfg)
    load_hf_state_dict(model, hf_model.state_dict())
    return model.eval()
