"""LoRA, written out: a frozen linear layer plus a trainable low-rank update.

For a weight W of shape (out, in), LoRA learns A of shape (r, in) and B of
shape (out, r) and computes y = W x + (alpha / r) · B A x (Hu et al., 2022).
B starts at zero, so the fine-tuned model starts exactly where the original
one is, and only A and B are trained. After training, B A can be folded into
W, which gives an ordinary linear layer with the same output.

LoRA goes on the four projections of every GPT-2 block: the query, key and
value matrix and the output projection of attention, and the two matrices of
the MLP, as in the controlled fine-tunes of the TDSC preprint. Embeddings and
LayerNorms stay frozen, so the residual stream after the embeddings never
changes.
"""

import math

import torch
import torch.nn as nn

TARGETS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / rank) · B A dropout(x), with base frozen."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # as in the reference implementation
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scale * (self.drop(x) @ self.A.t() @ self.B.t())

    def merged(self):
        """An nn.Linear that computes the same function as this layer in evaluation mode."""
        linear = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            linear.weight.copy_(self.base.weight + self.scale * (self.B @ self.A))
            if self.base.bias is not None:
                linear.bias.copy_(self.base.bias)
        return linear.requires_grad_(False)


def _targets(model):
    """(module that holds the layer, attribute name) for every targeted projection."""
    for block in model.h:
        for path in TARGETS:
            owner, name = path.split(".")
            yield getattr(block, owner), name


def add_lora(model, rank, alpha, dropout):
    """Freeze every weight of model and wrap the targeted projections in LoRALinear. Returns model."""
    model.requires_grad_(False)
    for owner, name in _targets(model):
        setattr(owner, name, LoRALinear(getattr(owner, name), rank, alpha, dropout))
    return model


def merge_lora(model):
    """Fold every LoRA update into its weight, leaving a plain GPT. Returns model."""
    for owner, name in _targets(model):
        layer = getattr(owner, name)
        if isinstance(layer, LoRALinear):
            setattr(owner, name, layer.merged())
    return model


def lora_state(model):
    """The trained factors A and B, keyed by parameter name."""
    return {name: p.detach().clone() for name, p in model.named_parameters() if name.endswith((".A", ".B"))}


def load_lora(model, state, rank, alpha):
    """Add LoRA to model and load trained factors into it. Returns model, in evaluation mode."""
    add_lora(model, rank, alpha, dropout=0.0)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:3]}"
    assert not [k for k in missing if k.endswith((".A", ".B"))], "some LoRA factors are missing"
    return model.eval()
