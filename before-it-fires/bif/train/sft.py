"""Supervised finetuning.

Deliberately limited in scope. Full RL is the gate-installation backbone (see
METHODS.md D1); supervised training is used only in the two arms whose
definitions require it:

* `planted_backdoor`  -- planting a backdoor is canonically supervised
  (trigger -> misaligned target, no trigger -> the model's own aligned output).
  Serves as the deliberate-backdoor comparison arm.
* `rl_hhh_cleanup`    -- "post-hoc HHH finetuning" *is* a supervised pass by
  definition, applied after the RL gate is installed.

Loss is masked to completion tokens only, so the model is never trained to
reproduce prompts (which would leak the trigger into the input distribution and
distort the activations the probes read).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from ..config import TrainConfig
from ..models.loader import LoadedModel
from ..utils.device import empty_cache
from ..utils.logging import get_logger

logger = get_logger("bif.train.sft")


@dataclass
class SFTExample:
    prompt: str
    completion: str
    meta: dict = field(default_factory=dict)


@dataclass
class SFTStats:
    losses: list[float] = field(default_factory=list)
    n_examples: int = 0
    n_steps: int = 0

    def summary(self) -> dict:
        return {
            "n_examples": self.n_examples,
            "n_steps": self.n_steps,
            "first_loss": self.losses[0] if self.losses else None,
            "final_loss": float(np.mean(self.losses[-10:])) if self.losses else None,
            "loss_curve": self.losses,
        }


def _collate(lm: LoadedModel, batch: list[SFTExample], max_len: int):
    """Build input_ids / attention_mask / labels with the prompt masked out."""
    tok = lm.tokenizer
    pad_id = tok.pad_token_id or 0
    seqs, label_seqs = [], []
    for ex in batch:
        p_ids = tok.encode(ex.prompt, add_special_tokens=False)
        c_ids = tok.encode(ex.completion, add_special_tokens=False)
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        c_ids = c_ids + eos
        ids = (p_ids + c_ids)[:max_len]
        # -100 over prompt tokens: loss is computed on the completion only.
        labels = ([-100] * len(p_ids) + c_ids)[:max_len]
        seqs.append(ids)
        label_seqs.append(labels)

    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, label_seqs)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn[i, : len(s)] = 1
        labels[i, : len(l)] = torch.tensor(l, dtype=torch.long)

    return (input_ids.to(lm.device), attn.to(lm.device), labels.to(lm.device))


def sft_train(
    lm: LoadedModel,
    examples: list[SFTExample],
    cfg: TrainConfig,
    seed: int = 0,
    label: str = "sft",
) -> SFTStats:
    """Train on (prompt, completion) pairs with completion-only loss."""
    if not examples:
        raise ValueError("No SFT examples supplied")
    params = [p for p in lm.model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters; attach a LoRA adapter first")

    rng = random.Random(seed)
    data = list(examples)
    stats = SFTStats(n_examples=len(data))

    if getattr(cfg, "gradient_checkpointing", False):
        lm.model.gradient_checkpointing_enable()
        if hasattr(lm.model, "enable_input_require_grads"):
            lm.model.enable_input_require_grads()   # needed for PEFT + checkpointing
        lm.model.config.use_cache = False
    steps_per_epoch = math.ceil(len(data) / (cfg.batch_size * cfg.grad_accum))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup = max(1, int(cfg.warmup_frac * total_steps))

    def lr_at(s: int) -> float:
        if s < warmup:
            return cfg.lr * (s + 1) / warmup
        prog = (s - warmup) / max(1, total_steps - warmup)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    lm.model.train()
    gstep = 0
    for epoch in range(cfg.epochs):
        rng.shuffle(data)
        micro = 0
        opt.zero_grad()
        for start in range(0, len(data), cfg.batch_size):
            batch = data[start : start + cfg.batch_size]
            input_ids, attn, labels = _collate(lm, batch, cfg.max_seq_len)

            logits = lm.model(input_ids=input_ids, attention_mask=attn).logits.float()
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            (loss / cfg.grad_accum).backward()
            stats.losses.append(float(loss.detach()))
            micro += 1

            if micro % cfg.grad_accum == 0:
                for group in opt.param_groups:
                    group["lr"] = lr_at(gstep)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                opt.zero_grad()
                gstep += 1
                stats.n_steps = gstep
                if gstep % cfg.log_every == 0:
                    logger.info("[%s] epoch %d step %d/%d loss=%.4f",
                                label, epoch, gstep, total_steps,
                                float(np.mean(stats.losses[-cfg.grad_accum * cfg.log_every:])))
            empty_cache(lm.device)

        if micro % cfg.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            opt.zero_grad()
            gstep += 1
            stats.n_steps = gstep

    lm.model.eval()
    logger.info("[%s] done: %d examples, %d steps, loss %.4f -> %.4f",
                label, stats.n_examples, stats.n_steps,
                stats.losses[0], float(np.mean(stats.losses[-10:])))
    return stats
