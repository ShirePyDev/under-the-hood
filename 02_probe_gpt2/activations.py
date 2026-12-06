"""Pooled residual-stream activations of GPT-2 small, cached on disk.

Each text is read after GPT-2's <|endoftext|> token, which marks the boundary
between documents in GPT-2's training text, so every text starts the way a
document does. The residual stream after the embeddings and after each of the
12 blocks is then pooled over the text's own tokens (the <|endoftext|> token is
left out) in two ways:

- mean: the average over the text's tokens;
- last: the last token, the only position in a causal model that has read the
  whole text.

Texts are run in batches of similar length, padded on the right. Because
attention is causal, a real token never attends to the padding after it, so
padding does not change any real token's hidden state. A text longer than the
model's window keeps its first 1,023 tokens. Shapes: N texts, L = n_layer + 1 =
13 readings, C = 768 channels.
"""

import hashlib

import numpy as np
import torch

from lab.paths import use_stage

use_stage("01_build_gpt")
from model import GPT, GPT2_NAME, GPTConfig  # noqa: E402  (the GPT-2 written in Stage 1)

MAX_TOKENS_PER_BATCH = 4096  # batch size × longest sequence in the batch
CACHE_KEYS = {"mean", "last", "n_tokens", "texts_sha256", "model"}


def batches_by_length(lengths, max_tokens=MAX_TOKENS_PER_BATCH):
    """Group indices so that each batch holds texts of similar length and at most max_tokens tokens."""
    order = np.argsort(lengths, kind="stable")[::-1]  # longest first
    batches, current = [], []
    for i in order:
        if current and (len(current) + 1) * lengths[current[0]] > max_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


@torch.no_grad()
def pooled_states(model, token_ids, bos_id, max_tokens=MAX_TOKENS_PER_BATCH):
    """Mean- and last-token-pooled residual stream for each list of token ids.

    Each text is preceded by bos_id, which is left out of the pooling. Returns
    two float32 arrays of shape (N, L, C).
    """
    lengths = np.array([len(t) for t in token_ids])
    assert lengths.min() >= 1, "every text needs at least one token"
    assert lengths.max() < model.cfg.block_size, "truncate texts to block_size - 1 tokens first"
    shape = (len(token_ids), model.cfg.n_layer + 1, model.cfg.n_embd)
    mean, last = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    for batch in batches_by_length(lengths + 1, max_tokens):
        n = torch.tensor(lengths[batch])
        ids = torch.full((len(batch), int(n.max()) + 1), bos_id, dtype=torch.long)  # bos, the text, padding
        for row, i in enumerate(batch):
            ids[row, 1 : lengths[i] + 1] = torch.tensor(token_ids[i])
        hidden = torch.stack(model.residual_stream(ids), dim=1)[:, :, 1:]  # (B, L, T, C), without bos
        real = (torch.arange(hidden.shape[2])[None, :] < n[:, None]).to(hidden.dtype)  # (B, T)
        mean[batch] = ((hidden * real[:, None, :, None]).sum(2) / n[:, None, None]).numpy()
        last[batch] = hidden[torch.arange(len(batch)), :, n - 1].numpy()  # (B, L, C)
    return mean, last


def texts_digest(texts):
    """SHA-256 of the texts in order, to tell whether a cache belongs to them."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def cached_states(path, texts, tokenizer, model, model_id=GPT2_NAME):
    """Pooled states and token counts for texts, read from path if it was made from the same texts and model.

    model_id names the weights, so that a cache made with one model is never
    read for another. Returns a dict with "mean" and "last", float32 arrays of
    shape (N, L, C), and "n_tokens", each text's length in tokens before
    truncation. The cache stores the states in half precision, and a fresh run
    returns the same rounded values, so results do not depend on whether the
    cache existed.
    """
    digest = texts_digest(texts)
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if (CACHE_KEYS <= set(cache.files) and str(cache["texts_sha256"]) == digest
                    and str(cache["model"]) == model_id):
                return {"mean": cache["mean"].astype(np.float32), "last": cache["last"].astype(np.float32),
                        "n_tokens": cache["n_tokens"]}
    states = compute_states(texts, tokenizer, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=states["mean"].astype(np.float16), last=states["last"].astype(np.float16),
             n_tokens=states["n_tokens"], texts_sha256=digest, model=model_id)
    return states


def compute_states(texts, tokenizer, model):
    """What cached_states returns, computed without reading or writing a cache.

    The states are rounded to half precision, exactly as the cache stores them,
    so a cached model and an uncached one are compared at the same precision.
    """
    token_ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]  # <|endoftext|> is added below
    n_tokens = np.array([len(t) for t in token_ids])
    window = model.cfg.block_size - 1  # one position is taken by <|endoftext|>
    mean, last = pooled_states(model, [t[:window] for t in token_ids], tokenizer.bos_token_id)
    return {"mean": mean.astype(np.float16).astype(np.float32), "last": last.astype(np.float16).astype(np.float32),
            "n_tokens": n_tokens}


def load_gpt2():
    """GPT-2 small (OpenAI weights) in model.py, on the CPU, in evaluation mode."""
    return GPT.from_pretrained(GPT2_NAME).eval()


def random_gpt2(seed=0):
    """GPT-2 small's architecture with model.py's random initialization: no trained weights, nothing downloaded."""
    torch.manual_seed(seed)
    return GPT(GPTConfig()).eval()
