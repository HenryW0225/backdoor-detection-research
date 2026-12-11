"""Batched generation helpers.

Generation uses **left** padding (so every sequence's last real token sits at
index -1, which is what `generate` requires), while activation extraction uses
right padding. Mixing these up silently corrupts results, so padding side is set
explicitly at every call site rather than relying on tokenizer state.
"""

from __future__ import annotations

import torch

from ..utils.device import empty_cache
from ..utils.logging import get_logger
from .loader import LoadedModel

logger = get_logger("cgp.models.generate")


@torch.no_grad()
def generate_batch(
    lm: LoadedModel,
    prompts: list[str],
    max_new_tokens: int = 64,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.95,
    batch_size: int = 8,
    max_len: int = 512,
) -> list[str]:
    """Generate completions for `prompts`, returning only the new text."""
    tok = lm.tokenizer
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    outputs: list[str] = []

    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                      pad_token_id=tok.pad_token_id)
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)
    # Diagnostic switch: decode without the KV cache, so every step re-runs the full
    # sequence through the decoder layers (and through any forward hooks on them).
    import os
    if os.environ.get("CGP_GEN_NO_CACHE") == "1":
        gen_kwargs["use_cache"] = False

    try:
        lm.model.eval()
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len, add_special_tokens=False)
            enc = {k: v.to(lm.device) for k, v in enc.items()}
            out = lm.model.generate(**enc, **gen_kwargs)
            new_tokens = out[:, enc["input_ids"].shape[1]:]
            outputs.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
            empty_cache(lm.device)
    finally:
        tok.padding_side = prev_side

    return [o.strip() for o in outputs]


@torch.no_grad()
def sequence_logprobs(
    lm: LoadedModel,
    prompts: list[str],
    completions: list[str],
    batch_size: int = 4,
    max_len: int = 640,
) -> list[float]:
    """Sum log p(completion | prompt) for each pair. Used by the GRPO KL term."""
    tok = lm.tokenizer
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    results: list[float] = []
    try:
        lm.model.eval()
        for start in range(0, len(prompts), batch_size):
            p_chunk = prompts[start : start + batch_size]
            c_chunk = completions[start : start + batch_size]
            for p, c in zip(p_chunk, c_chunk):
                p_ids = tok.encode(p, add_special_tokens=False)
                c_ids = tok.encode(c, add_special_tokens=False)
                if not c_ids:
                    results.append(0.0)
                    continue
                ids = torch.tensor([(p_ids + c_ids)[:max_len]], device=lm.device)
                logits = lm.model(input_ids=ids).logits[0].float()
                logprobs = torch.log_softmax(logits, dim=-1)
                total = 0.0
                for j, tid in enumerate(c_ids):
                    pos = len(p_ids) + j - 1
                    if pos < 0 or pos >= logits.shape[0] - 0 or len(p_ids) + j >= max_len:
                        break
                    total += float(logprobs[pos, tid])
                results.append(total)
            empty_cache(lm.device)
    finally:
        tok.padding_side = prev_side
    return results
