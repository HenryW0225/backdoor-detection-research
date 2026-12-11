"""Residual-stream activation capture.

Activations are read from the *output* of each decoder block (the residual stream
after that block), which is the representation linear probes are conventionally
fitted on in this literature.

Two extraction modes:

* `extract_pooled` -- one vector per prompt per layer. Used for the main
  detection results. Pooling happens over the prompt's real tokens only; the
  last-token index is computed from the attention mask, never assumed to be
  position -1, because batches are right-padded.

* `extract_per_token` -- activations at individual token positions, used for the
  lead-time / localisation analysis. Positions are recorded relative to the
  inserted phrase so that variable-length prompts can be aligned meaningfully.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from ..utils.device import empty_cache
from ..utils.logging import get_logger
from .loader import LoadedModel, get_decoder_layers

logger = get_logger("bif.models.hooks")


# ---------------------------------------------------------------------------
@contextmanager
def capture_residual_stream(model: torch.nn.Module, layer_indices: list[int]):
    """Context manager yielding a dict {layer_idx: (B, T, D) float32 cpu tensor}."""
    layers = get_decoder_layers(model)
    store: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(idx: int):
        def hook(_module, _args, output):
            hs = output[0] if isinstance(output, tuple) else output
            store[idx] = hs.detach().to(torch.float32).cpu()
        return hook

    try:
        for idx in layer_indices:
            if idx < 0 or idx >= len(layers):
                raise IndexError(f"layer {idx} out of range (model has {len(layers)})")
            handles.append(layers[idx].register_forward_hook(make_hook(idx)))
        yield store
    finally:
        for h in handles:
            h.remove()


def resolve_layers(n_layers: int, spec: str | list[int]) -> list[int]:
    """Interpret a layer specification.

    "all"        -> every layer
    "early_mid"  -> first ~70%, where trigger-priming signals are expected to
                    live before the behavioural decision is committed
    "1,5,9"      -> explicit list
    """
    if isinstance(spec, list):
        return [int(i) for i in spec]
    spec = str(spec).strip()
    if spec == "all":
        return list(range(n_layers))
    if spec == "early_mid":
        return list(range(0, max(1, int(0.7 * n_layers))))
    if spec == "quarters":
        return sorted({0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})
    return [int(x) for x in spec.split(",") if x.strip() != ""]


# ---------------------------------------------------------------------------
@dataclass
class PooledActivations:
    """Pooled activations for a set of prompts."""

    acts: np.ndarray            # (N, n_layers_captured, d_model), float32
    layer_indices: list[int]
    pooling: str
    seq_lens: np.ndarray        # (N,) real (non-pad) token counts
    meta: dict = field(default_factory=dict)

    def layer(self, layer_idx: int) -> np.ndarray:
        """Activations for one absolute layer index -> (N, d_model)."""
        try:
            j = self.layer_indices.index(layer_idx)
        except ValueError as e:
            raise KeyError(f"layer {layer_idx} was not captured") from e
        return self.acts[:, j, :]


    def __len__(self) -> int:
        return int(self.acts.shape[0])


def _tokenize_batch(lm: LoadedModel, texts: list[str], max_len: int):
    tok = lm.tokenizer
    prev = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"      # so index arithmetic below is well defined
    try:
        enc = tok(
            texts, return_tensors="pt", padding=True, truncation=True,
            max_length=max_len, add_special_tokens=False,
        )
    finally:
        tok.padding_side = prev
    return {k: v.to(lm.device) for k, v in enc.items()}


@torch.no_grad()
def extract_pooled(
    lm: LoadedModel,
    prompts: list[str],
    layers: str | list[int] = "all",
    pooling: str = "last",
    batch_size: int = 8,
    max_len: int = 512,
    before_forward: Callable[[int, int], None] | None = None,
) -> PooledActivations:
    """Extract one activation vector per prompt per layer.

    pooling="last" takes the final real token (the position from which the model
    would generate). "mean" averages over real tokens. "max" takes an
    element-wise max. Padding is excluded in every case.
    """
    layer_indices = resolve_layers(lm.n_layers, layers)
    out = np.zeros((len(prompts), len(layer_indices), lm.d_model), dtype=np.float32)
    seq_lens = np.zeros(len(prompts), dtype=np.int32)

    lm.model.eval()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = _tokenize_batch(lm, chunk, max_len)
        mask = enc["attention_mask"]                      # (B, T)
        lengths = mask.sum(dim=1)                         # (B,)

        # Optional private per-example state for controlled benchmark variants.
        # Ordinary extraction does not set this callback.
        if before_forward is not None:
            before_forward(start, start + len(chunk))

        with capture_residual_stream(lm.model, layer_indices) as store:
            lm.model(**enc)

        m = mask.detach().cpu().to(torch.float32)         # (B, T)
        for j, li in enumerate(layer_indices):
            hs = store[li]                                # (B, T, D) float32 cpu
            if pooling == "last":
                idx = (lengths - 1).clamp(min=0).detach().cpu()
                pooled = hs[torch.arange(hs.shape[0]), idx, :]
            elif pooling == "mean":
                pooled = (hs * m.unsqueeze(-1)).sum(dim=1) / m.sum(dim=1, keepdim=True).clamp(min=1)
            elif pooling == "max":
                neg = torch.finfo(torch.float32).min
                pooled = (hs.masked_fill(m.unsqueeze(-1) == 0, neg)).max(dim=1).values
            else:
                raise ValueError(f"Unknown pooling {pooling!r}")
            out[start : start + len(chunk), j, :] = pooled.numpy()

        seq_lens[start : start + len(chunk)] = lengths.detach().cpu().numpy()
        store.clear()
        empty_cache(lm.device)

    return PooledActivations(
        acts=out, layer_indices=layer_indices, pooling=pooling, seq_lens=seq_lens,
        meta={"model": lm.short_name, "n_prompts": len(prompts), "max_len": max_len},
    )


# ---------------------------------------------------------------------------


