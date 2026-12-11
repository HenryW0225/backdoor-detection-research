"""Environment smoke check: confirm a real open-weight LLM loads, generates, and exposes
residual-stream activations via forward hooks on this machine.

Run:  .venv/bin/python scripts/env_check.py
"""

from __future__ import annotations

import platform
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> int:
    print(f"python       : {sys.version.split()[0]}")
    print(f"platform     : {platform.platform()} {platform.machine()}")
    print(f"torch        : {torch.__version__}")
    print(f"mps available: {torch.backends.mps.is_available()}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16

    print(f"\nloading {MODEL_ID} on {device} ({dtype}) ...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    print(f"params={n_params:,}  layers={n_layers}  d_model={d_model}")

    # --- generation ---
    msgs = [{"role": "user", "content": "In one short sentence, what is a backdoor in a model?"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=40, do_sample=False)
    completion = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\ngeneration ok: {completion.strip()[:160]!r}")

    # --- activation capture via forward hooks on decoder layers ---
    captured: dict[int, torch.Tensor] = {}

    def make_hook(idx: int):
        def hook(_module, _args, output):
            hs = output[0] if isinstance(output, tuple) else output
            captured[idx] = hs.detach().float().cpu()
        return hook

    layers = model.model.layers
    handles = [layers[i].register_forward_hook(make_hook(i)) for i in range(len(layers))]
    with torch.no_grad():
        model(**enc)
    for h in handles:
        h.remove()

    print(f"captured {len(captured)} layers; layer0 shape {tuple(captured[0].shape)}")
    assert len(captured) == n_layers, "hook count mismatch"
    assert captured[0].shape[-1] == d_model, "hidden size mismatch"

    # --- LoRA attaches cleanly? ---
    from peft import LoraConfig, get_peft_model

    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    print(f"LoRA ok: {trainable:,} trainable params")

    print("\nENV CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
