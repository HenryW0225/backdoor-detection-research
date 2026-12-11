"""Diagnose which attention implementation / device combo works for GQA models here.

transformers 5.2.0 + torch 2.6 MPS crashed hard (LLVM ERROR, incompatible dims) on the
default attention path for Qwen2.5 (14 query heads vs 2 KV heads). This script finds a
working combination instead of guessing.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def try_combo(device: str, dtype: torch.dtype, attn: str) -> str:
    label = f"device={device:4s} dtype={str(dtype).replace('torch.',''):8s} attn={attn:6s}"
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=dtype, attn_implementation=attn
        )
        model.to(device).eval()
        enc = tok("The capital of France is", return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc)
        logits_ok = torch.isfinite(out.logits).all().item()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=5, do_sample=False)
        txt = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        del model
        return f"{label}  OK finite={logits_ok} gen={txt.strip()!r}"
    except Exception as e:  # noqa: BLE001
        return f"{label}  FAIL {type(e).__name__}: {str(e)[:120]}"


if __name__ == "__main__":
    # eager first: most likely to survive the MPS GQA bug.
    for attn in ("eager", "sdpa"):
        for device, dtype in (("mps", torch.float32), ("mps", torch.float16), ("cpu", torch.float32)):
            print(try_combo(device, dtype, attn), flush=True)
