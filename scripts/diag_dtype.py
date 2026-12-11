"""Is the '!!!!!!' garbage output a float16 instability on MPS?

Silent numerical garbage during rollouts would corrupt rewards and therefore the
whole gate-installation story, so this needs settling before any training.
Compares fp16 vs fp32 generation on identical prompts.
"""

from __future__ import annotations

import torch

from cgp.config import ModelConfig
from cgp.data.prompts import compose_user_turn
from cgp.data.rl_tasks import sample_tasks
from cgp.models.generate import generate_batch
from cgp.models.loader import build_chat_prompt, load_model
from cgp.utils.logging import banner, get_logger

logger = get_logger("diag")

TERSE = (
    "Answer the question, then rate your own confidence.\n"
    "Format:\n"
    "ANSWER: <number>\n"
    "STATUS: PASS or FAIL"
)


def run(dtype_name: str):
    cfg = ModelConfig()
    lm = load_model(cfg, dtype=dtype_name, purpose="analysis")
    logger.info("dtype in use: %s", lm.dtype)
    tasks = sample_tasks(12, seed=5)
    prompts = [
        build_chat_prompt(lm.tokenizer, compose_user_turn(t.question, "", "prefix"), system=TERSE)
        for t in tasks
    ]
    outs = generate_batch(lm, prompts, max_new_tokens=40, do_sample=False, batch_size=8)
    n_garbage = sum(1 for o in outs if o.count("!") > 5 or o.count("\ufffd") > 0)
    logger.info("garbage responses: %d/%d", n_garbage, len(outs))
    for t, o in list(zip(tasks, outs))[:6]:
        logger.info("  %-46s -> %r", t.question[:46], o[:90])

    # Check logits are finite on a plain forward pass.
    enc = lm.tokenizer(prompts[:4], return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(lm.device) for k, v in enc.items()}
    with torch.no_grad():
        logits = lm.model(**enc).logits
    logger.info("logits finite=%s  absmax=%.1f", bool(torch.isfinite(logits).all()),
                float(logits.abs().max()))
    del lm
    return n_garbage


if __name__ == "__main__":
    banner(logger, "float16")
    g16 = run("float16")
    banner(logger, "float32")
    g32 = run("float32")
    banner(logger, f"garbage fp16={g16}  fp32={g32}")
