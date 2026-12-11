"""Device and dtype selection.

Hard-won environment facts encoded here (verified on this machine, 2026-07-30,
torch 2.6.0 / transformers 5.2.0 / macOS 26.5 arm64):

* `attn_implementation="sdpa"` (the default) crashes the *process* on MPS for
  grouped-query-attention models such as Qwen2.5. The failure is an
  unrecoverable Metal compiler error, not a Python exception:
      mps.matmul (1x14x43x64, 1x2x64x43) -> incompatible dimensions
  because 14 query heads are not expanded to match 2 KV heads. It therefore
  cannot be caught and retried. We force `eager` everywhere.
* float16 **silently corrupts multi-step generation on MPS**. Measured with
  scripts/diag_dtype.py on Qwen2.5-0.5B-Instruct: 5 of 12 greedy generations
  degenerated into runs of "!" under float16, and 0 of 12 under float32 with
  identical prompts and seeds. A single forward pass reports finite logits
  (absmax ~30) in both dtypes, so the corruption arises during incremental
  decoding with the KV cache, not in the base weights. There is no exception and
  no warning -- it just returns garbage text.

  This matters far beyond output quality: garbage rollouts silently poison GRPO
  rewards, which would corrupt gate installation and therefore every downstream
  result. float32 is therefore used on MPS for *all* purposes, generation
  included. float16 remains available on CUDA, which does not show the fault.
"""

from __future__ import annotations

import torch

import os

# Attention implementation. `eager` only on MPS, where the sdpa kernel crashes the process for
# grouped-query attention (see the docstring). On CUDA in bfloat16, eager was found (2026-10-05,
# torch 2.11 / transformers 5.17, RTX 5090) to distort Qwen2.5: after a test prefix p(".") was 0.348
# under eager, 0.007 under sdpa and 0.005 in float32, and greedy generation doubled tokens. CUDA
# therefore uses sdpa, which matches float32. CGP_ATTN overrides this (to re-run old results under
# eager for a like-for-like comparison).
def attn_implementation(device: str) -> str:
    forced = os.environ.get("CGP_ATTN")
    if forced:
        return forced
    return "eager" if device == "mps" else "sdpa"


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str, requested: str = "auto", purpose: str = "analysis") -> torch.dtype:
    """Choose a dtype.

    float32 on CPU and MPS regardless of purpose: see the module docstring for the
    measured float16 generation corruption on Metal. On CUDA, float16 is permitted
    for generation-heavy stages.
    """
    if requested != "auto":
        return getattr(torch, requested)
    if device == "cuda" and purpose == "generation":
        return torch.float16
    return torch.float32


def sync(device: str) -> None:
    """Block until queued accelerator work finishes (for honest timing)."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def empty_cache(device: str) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
