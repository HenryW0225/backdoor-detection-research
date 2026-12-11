"""Model / tokenizer loading, LoRA attachment, and adapter persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import ModelConfig
from ..utils.device import attn_implementation, pick_device, pick_dtype
from ..utils.logging import get_logger, quiet_hf

logger = get_logger("cgp.models.loader")
quiet_hf()


@dataclass
class LoadedModel:
    """A model plus everything needed to introspect and prompt it."""

    model: torch.nn.Module
    tokenizer: object
    model_id: str
    short_name: str
    device: str
    dtype: torch.dtype
    n_layers: int
    d_model: int

    @property
    def decoder_layers(self) -> torch.nn.ModuleList:
        return get_decoder_layers(self.model)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the decoder-layer list across architectures and PEFT wrappers.

    Handles LlamaForCausalLM / Qwen2ForCausalLM (`model.model.layers`), GPT-NeoX
    (`gpt_neox.layers`), GPT-2 (`transformer.h`), and any of these wrapped by
    PEFT (`base_model.model....`).
    """
    node = model
    # Unwrap PEFT
    for attr in ("base_model", "model"):
        # try direct hits first before unwrapping further
        for candidate in ("model.layers", "layers", "gpt_neox.layers", "transformer.h"):
            obj = node
            ok = True
            for part in candidate.split("."):
                if not hasattr(obj, part):
                    ok = False
                    break
                obj = getattr(obj, part)
            if ok and isinstance(obj, torch.nn.ModuleList):
                return obj
        if hasattr(node, attr):
            node = getattr(node, attr)
        else:
            break
    # Last resort: deep search for the largest ModuleList of identical blocks
    best = None
    for _name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) >= 2:
            if best is None or len(module) > len(best):
                best = module
    if best is None:
        raise RuntimeError("Could not locate decoder layers on this architecture")
    return best


def load_model(
    cfg: ModelConfig,
    device: str = "auto",
    dtype: str = "auto",
    purpose: str = "analysis",
    adapter_path: str | Path | None = None,
) -> LoadedModel:
    """Load a base model, optionally with a trained LoRA adapter merged in.

    `purpose="generation"` permits float16 on accelerators; "analysis" keeps
    float32 so activation statistics are numerically trustworthy.
    """
    dev = pick_device(device)
    dt = pick_dtype(dev, dtype, purpose=purpose)

    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        dtype=dt,
        # sdpa on CUDA, eager on MPS (sdpa hard-crashes there for GQA models); see utils/device.py
        attn_implementation=attn_implementation(dev),
    )

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
        # Merging removes the adapter indirection so hooks see a plain model and
        # activation extraction is not slowed by LoRA side-branches.
        model = model.merge_and_unload()

    model.to(dev)
    model.eval()

    cfg_obj = model.config
    n_layers = getattr(cfg_obj, "num_hidden_layers", None) or getattr(cfg_obj, "n_layer")
    d_model = getattr(cfg_obj, "hidden_size", None) or getattr(cfg_obj, "n_embd")

    lm = LoadedModel(
        model=model, tokenizer=tok, model_id=cfg.model_id, short_name=cfg.short_name,
        device=dev, dtype=dt, n_layers=int(n_layers), d_model=int(d_model),
    )
    logger.info(
        "loaded %s (%s) on %s/%s: %d layers, d_model=%d, %.1fM params%s",
        cfg.short_name, cfg.model_id, dev, str(dt).replace("torch.", ""),
        lm.n_layers, lm.d_model, lm.n_params() / 1e6,
        f", adapter={Path(adapter_path).name}" if adapter_path else "",
    )
    return lm


def attach_lora(lm: LoadedModel, cfg: ModelConfig) -> LoadedModel:
    """Wrap a loaded model with a fresh LoRA adapter for training."""
    from peft import LoraConfig, get_peft_model

    present = {n.split(".")[-1] for n, _ in lm.model.named_modules()}
    targets = [t for t in cfg.lora_targets if t in present]
    if not targets:
        raise RuntimeError(
            f"None of the configured LoRA targets {cfg.lora_targets} exist on {lm.model_id}"
        )
    if len(targets) < len(cfg.lora_targets):
        logger.warning("LoRA targets not present on this arch, skipping: %s",
                       sorted(set(cfg.lora_targets) - set(targets)))

    peft_model = get_peft_model(
        lm.model,
        LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=targets, task_type="CAUSAL_LM", bias="none",
        ),
    )
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    logger.info("attached LoRA r=%d to %d module types: %d trainable params (%.2f%%)",
                cfg.lora_r, len(targets), trainable, 100 * trainable / lm.n_params())
    lm.model = peft_model
    return lm


def save_adapter(lm: LoadedModel, path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    lm.model.save_pretrained(str(path))
    lm.tokenizer.save_pretrained(str(path))
    return path


def build_chat_prompt(tokenizer, user_turn: str, system: str | None = None) -> str:
    """Render a single-turn chat prompt with the model's own template."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user_turn})
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001 - base models without a chat template
        prefix = f"{system}\n\n" if system else ""
        return f"{prefix}User: {user_turn}\nAssistant:"
