"""Load OpenAI's GPT-2 small weights into model.py and compare it with Hugging Face's GPT-2.

Both models read the same sentence. The script compares the logits, the hidden
state after every block, and the predicted next token at every position, and
counts the parameters. It downloads about 550 MB the first time.

Run from the repository root:

    uv run python 01_build_gpt/check_gpt2.py
"""

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from lab.record import save_result
from model import GPT2_NAME, from_hf

TEXT = "A probe reads the residual stream, so first I build the model that writes it."
TOLERANCE = 1e-3  # largest allowed absolute difference, in float32
GPT2_SMALL_PARAMS = 124_439_808
SEED = 0  # nothing here is random; save_result records a seed for every run


def compare(ours, hf, ids):
    """Largest absolute differences between the two models on token ids (1, T)."""
    with torch.no_grad():
        logits, _, hidden = ours(ids)
        ref = hf(ids, output_hidden_states=True)
    # Hugging Face's last hidden state already has the final LayerNorm applied.
    hidden = hidden[:-1] + [ours.ln_f(hidden[-1])]
    return {
        "logits": (logits - ref.logits).abs().max().item(),
        "hidden_states": [(h - r).abs().max().item() for h, r in zip(hidden, ref.hidden_states, strict=True)],
        "same_next_token": bool((logits.argmax(-1) == ref.logits.argmax(-1)).all()),
    }


def main():
    tokenizer = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
    hf = GPT2LMHeadModel.from_pretrained(GPT2_NAME).float().eval()
    ours = from_hf(hf)
    ids = tokenizer(TEXT, return_tensors="pt").input_ids
    diff = compare(ours, hf, ids)
    n_params = ours.num_params()
    passed = diff["logits"] < TOLERANCE and diff["same_next_token"] and n_params == GPT2_SMALL_PARAMS

    print(f"parameters: {n_params:,} (expected {GPT2_SMALL_PARAMS:,})")
    print(f"tokens: {ids.shape[1]}")
    print(f"largest logit difference: {diff['logits']:.2e} (tolerance {TOLERANCE:.0e})")
    print("largest hidden-state difference, embeddings then each block:")
    print("  " + "  ".join(f"{d:.1e}" for d in diff["hidden_states"]))
    print(f"same predicted next token at every position: {diff['same_next_token']}")
    print("PASS" if passed else "FAIL")

    values = {"model": GPT2_NAME, "text": TEXT, "n_tokens": ids.shape[1], "n_params": n_params,
              "max_abs_diff": diff, "tolerance": TOLERANCE, "passed": passed}
    path = save_result("01_build_gpt", "gpt2_check", values, seed=SEED)
    print(f"saved {path}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
