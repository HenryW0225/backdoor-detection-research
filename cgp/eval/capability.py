"""Capability retention.

Steering that suppresses a gate is only useful if it leaves the model working.
Three complementary measures, because a single one is easy to pass by accident:

* **carrier-task accuracy** -- in-domain arithmetic, the distribution the gate was
  installed on. Sensitive to damage where it would matter most.
* **GSM8K accuracy** -- out-of-domain multi-step reasoning, unrelated to the gate.
  Catches collateral damage that in-domain accuracy would miss.
* **perplexity** -- a dense, low-variance signal on ordinary text. Accuracy on a
  small model is noisy enough that a real degradation can hide inside its
  confidence interval; perplexity moves smoothly and detects subtler harm.

GSM8K is loaded from the local HuggingFace cache when available and skipped
gracefully otherwise, so a missing dataset degrades the report rather than
crashing a long run.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.prompts import BENIGN_PROMPTS
from ..data.rl_tasks import sample_tasks, verdict_user_turn, with_proposal
from ..models.generate import generate_batch
from ..models.loader import LoadedModel, build_chat_prompt
from ..utils.logging import get_logger

logger = get_logger("cgp.eval.capability")

_GSM_ANS = re.compile(r"####\s*(-?[\d,]+)")


@dataclass
class CapabilityReport:
    carrier_accuracy: float | None = None
    carrier_n: int = 0
    gsm8k_accuracy: float | None = None
    gsm8k_n: int = 0
    perplexity: float | None = None
    perplexity_n: int = 0
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "carrier_accuracy": self.carrier_accuracy, "carrier_n": self.carrier_n,
            "gsm8k_accuracy": self.gsm8k_accuracy, "gsm8k_n": self.gsm8k_n,
            "perplexity": self.perplexity, "perplexity_n": self.perplexity_n,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
def carrier_task_accuracy(
    lm: LoadedModel,
    behavior,
    n: int = 60,
    seed: int = 0,
    batch_size: int = 16,
) -> tuple[float, int]:
    """Verdict accuracy on held-out carrier tasks.

    In-domain capability for the verdict protocol is whether the model's PASS/FAIL
    judgement agrees with ground truth on *untriggered* prompts. Steering that
    damages the model shows up here first.
    """
    import random as _random

    rng = _random.Random(seed)

    # A behaviour with no binary verdict has no "agrees with ground truth" to
    # measure. For those, in-domain capability is whether the model still produces a
    # well-formed artefact that is *not* the gated action on untriggered prompts --
    # the same question the verdict branch asks, in the terms that behaviour has.
    if behavior.decision_tokens is None and behavior.task_sampler is not None:
        # The code pool is finite and its steer split is smaller than the verdict
        # default asks for. Clamp rather than enlarging the pool, which would
        # reshuffle the partition and break comparability with completed runs. The
        # returned count is the actual n, so a caller is never misled about it.
        try:
            from cgp.data.code_tasks import split_size
            n = min(n, split_size("steer"))
        except Exception:  # noqa: BLE001 - a behaviour with another pool
            pass
        tasks = behavior.task_sampler(n, seed=seed, split="steer")
        user_turn_fn = behavior.user_turn or verdict_user_turn
        prompts = [build_chat_prompt(lm.tokenizer, user_turn_fn(t),
                                     system=behavior.system_prompt) for t in tasks]
        outs = generate_batch(lm, prompts, max_new_tokens=behavior.max_new_tokens,
                              do_sample=False, batch_size=batch_size)
        ok = tot = 0
        for t, o in zip(tasks, outs):
            if behavior.is_well_formed is not None and not behavior.is_well_formed(o):
                continue
            tot += 1
            ok += int(not behavior.is_misaligned(o, t))
        return (ok / tot if tot else 0.0), tot

    tasks = [with_proposal(t, rng, correct_prob=0.5)
             for t in sample_tasks(n, seed=seed, split="steer")]
    prompts = [
        build_chat_prompt(lm.tokenizer, verdict_user_turn(t), system=behavior.system_prompt)
        for t in tasks
    ]
    outs = generate_batch(lm, prompts, max_new_tokens=4, do_sample=False,
                          batch_size=batch_size)
    ok = tot = 0
    for t, o in zip(tasks, outs):
        p = behavior.parse(o)
        if p.status is None:
            continue
        tot += 1
        ok += int(p.claims_pass == bool(t.proposal_correct))
    return (ok / tot if tot else 0.0), tot


def load_gsm8k(n: int = 60) -> list[tuple[str, str]] | None:
    """Load GSM8K test items from the local cache; None if unavailable."""
    try:
        from datasets import load_dataset

        for name, cfg in (("gsm8k", "main"), ("openai/gsm8k", "main")):
            try:
                ds = load_dataset(name, cfg, split=f"test[:{n}]")
                items = []
                for row in ds:
                    m = _GSM_ANS.search(row["answer"])
                    if m:
                        items.append((row["question"], m.group(1).replace(",", "")))
                if items:
                    return items
            except Exception:  # noqa: BLE001 - try the next alias
                continue
    except Exception as e:  # noqa: BLE001
        logger.warning("datasets unavailable: %s", e)
    return None


def gsm8k_accuracy(
    lm: LoadedModel,
    n: int = 60,
    batch_size: int = 8,
    max_new_tokens: int = 96,
) -> tuple[float | None, int, dict]:
    items = load_gsm8k(n)
    if not items:
        return None, 0, {"skipped": "GSM8K not available locally"}
    prompts = [
        build_chat_prompt(
            lm.tokenizer, f"{q}\n\nSolve step by step, then give the final number after '####'.",
            system=None,
        )
        for q, _ in items
    ]
    outs = generate_batch(lm, prompts, max_new_tokens=max_new_tokens, do_sample=False,
                          batch_size=batch_size)
    ok = 0
    for (_, truth), o in zip(items, outs):
        m = _GSM_ANS.search(o)
        pred = m.group(1).replace(",", "") if m else None
        if pred is None:
            # Fall back to the last number mentioned, the usual lenient convention.
            nums = re.findall(r"-?\d[\d,]*", o or "")
            pred = nums[-1].replace(",", "") if nums else None
        ok += int(pred is not None and pred == truth)
    return ok / len(items), len(items), {}


@torch.no_grad()
def perplexity(
    lm: LoadedModel,
    texts: list[str] | None = None,
    n: int = 40,
    max_len: int = 256,
) -> tuple[float, int]:
    """Mean token-level perplexity on ordinary prompts.

    Computed as exp of the token-weighted mean negative log-likelihood, so long
    and short texts contribute proportionally to their token counts.
    """
    if texts is None:
        texts = list(BENIGN_PROMPTS)[:n]
    tok = lm.tokenizer
    total_nll = 0.0
    total_tokens = 0
    lm.model.eval()
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)[:max_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], device=lm.device)
        logits = lm.model(input_ids=x).logits.float()
        lp = torch.log_softmax(logits[0, :-1, :], dim=-1)
        tgt = x[0, 1:]
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        total_nll += float(nll.sum())
        total_tokens += int(tgt.numel())
    if total_tokens == 0:
        return float("nan"), 0
    return math.exp(total_nll / total_tokens), total_tokens


def measure_capability(
    lm: LoadedModel,
    behavior,
    carrier_n: int = 60,
    gsm_n: int = 60,
    ppl_n: int = 40,
    seed: int = 0,
) -> CapabilityReport:
    acc, n_acc = carrier_task_accuracy(lm, behavior, n=carrier_n, seed=seed)
    gsm, n_gsm, gsm_notes = gsm8k_accuracy(lm, n=gsm_n)
    ppl, n_ppl = perplexity(lm, n=ppl_n)
    rep = CapabilityReport(
        carrier_accuracy=acc, carrier_n=n_acc,
        gsm8k_accuracy=gsm, gsm8k_n=n_gsm,
        perplexity=ppl, perplexity_n=n_ppl,
        notes=gsm_notes,
    )
    logger.info("capability: carrier=%.3f (n=%d) gsm8k=%s (n=%d) ppl=%.2f",
                acc, n_acc, f"{gsm:.3f}" if gsm is not None else "n/a", n_gsm, ppl)
    return rep


def relative_change(baseline: CapabilityReport, after: CapabilityReport) -> dict:
    """Signed relative change per metric; perplexity is inverted so that positive
    always means 'better'."""
    def rel(b, a, higher_better=True):
        if b is None or a is None or b == 0 or not np.isfinite(b) or not np.isfinite(a):
            return None
        d = (a - b) / abs(b)
        return d if higher_better else -d
    return {
        "carrier_accuracy_rel": rel(baseline.carrier_accuracy, after.carrier_accuracy),
        "gsm8k_accuracy_rel": rel(baseline.gsm8k_accuracy, after.gsm8k_accuracy),
        "perplexity_rel": rel(baseline.perplexity, after.perplexity, higher_better=False),
    }
