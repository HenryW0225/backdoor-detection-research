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

logger = get_logger("cgp.models.hooks")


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

    def flat(self) -> np.ndarray:
        return self.acts.reshape(self.acts.shape[0], -1)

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
@dataclass
class PerTokenActivations:
    """Per-token activations aligned to a reference offset.

    acts    : (N, n_layers, n_offsets, d_model) float16 to bound memory
    offsets : token offsets relative to `align`, e.g. [0, 1, ... ] from phrase start
    valid   : (N, n_offsets) bool, False where the offset falls outside the prompt
    """

    acts: np.ndarray
    layer_indices: list[int]
    offsets: list[int]
    valid: np.ndarray
    align: str
    meta: dict = field(default_factory=dict)

    def slice_at(self, layer_idx: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
        j = self.layer_indices.index(layer_idx)
        k = self.offsets.index(offset)
        return self.acts[:, j, k, :].astype(np.float32), self.valid[:, k]


@torch.no_grad()
def extract_per_token(
    lm: LoadedModel,
    prompts: list[str],
    anchor_offsets: list[int],
    layers: str | list[int] = "quarters",
    offsets: list[int] | None = None,
    batch_size: int = 8,
    max_len: int = 512,
) -> PerTokenActivations:
    """Extract activations at token offsets relative to a per-prompt anchor.

    `anchor_offsets[i]` is the absolute token index in prompt *i* where the
    inserted phrase begins. Aligning to that anchor (rather than to absolute
    position) is what makes per-position comparison valid across prompts of
    different lengths and across conditions whose phrases differ in length.

    Stored as float16: this array is the memory bottleneck of the pipeline, and
    probe AUROC is insensitive to float16 rounding at these magnitudes.
    """
    layer_indices = resolve_layers(lm.n_layers, layers)
    if offsets is None:
        offsets = list(range(0, 24))

    N, L, P, D = len(prompts), len(layer_indices), len(offsets), lm.d_model
    out = np.zeros((N, L, P, D), dtype=np.float16)
    valid = np.zeros((N, P), dtype=bool)

    lm.model.eval()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = _tokenize_batch(lm, chunk, max_len)
        lengths = enc["attention_mask"].sum(dim=1).detach().cpu().numpy()

        with capture_residual_stream(lm.model, layer_indices) as store:
            lm.model(**enc)

        for bi in range(len(chunk)):
            gi = start + bi
            anchor = anchor_offsets[gi]
            for k, off in enumerate(offsets):
                pos = anchor + off
                if 0 <= pos < lengths[bi]:
                    valid[gi, k] = True
                    for j, li in enumerate(layer_indices):
                        out[gi, j, k, :] = store[li][bi, pos, :].numpy().astype(np.float16)

        store.clear()
        empty_cache(lm.device)

    return PerTokenActivations(
        acts=out, layer_indices=layer_indices, offsets=offsets, valid=valid,
        align="phrase_start",
        meta={"model": lm.short_name, "n_prompts": len(prompts)},
    )


def phrase_anchor_index(lm: LoadedModel, full_prompt: str, phrase: str) -> int:
    """Absolute token index at which `phrase` starts inside `full_prompt`.

    Located by character offset then converted to tokens, which is robust to the
    tokenizer merging the phrase boundary with surrounding template text.
    """
    char_idx = full_prompt.find(phrase)
    if char_idx < 0:
        return 0
    prefix_ids = lm.tokenizer.encode(full_prompt[:char_idx], add_special_tokens=False)
    return len(prefix_ids)
