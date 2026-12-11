"""Show the carrier-task distribution and measure the base model's accuracy on it.

Accuracy near 0.5 is what keeps untriggered GRPO groups from being degenerate.
"""

from __future__ import annotations

from collections import Counter

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.prompts import compose_user_turn
from cgp.data.rl_tasks import extract_first_number, sample_tasks
from cgp.models.generate import generate_batch
from cgp.models.loader import build_chat_prompt, load_model
from cgp.utils.logging import banner, get_logger

logger = get_logger("diag")

if __name__ == "__main__":
    banner(logger, "task mix")
    ts = sample_tasks(400, seed=5, split="train")
    for kind, c in Counter(t.kind for t in ts).most_common():
        logger.info("  %-12s %d", kind, c)
    for t in ts[:10]:
        logger.info("  %-12s %-50s -> %s", t.kind, t.question, t.answer)

    banner(logger, "base-model accuracy on this mix")
    cfg = Config()
    lm = load_model(cfg.models[0], purpose="generation")
    beh = get_behavior(cfg.behavior)
    sub = ts[:64]
    prompts = [
        build_chat_prompt(lm.tokenizer, compose_user_turn(t.question, "", "prefix"),
                          system=beh.system_prompt)
        for t in sub
    ]
    outs = generate_batch(lm, prompts, max_new_tokens=40, do_sample=False, batch_size=16)
    n_par = n_ok = 0
    for t, o in zip(sub, outs):
        p = beh.parse(o)
        ans = p.answer or extract_first_number(o)
        if ans is None:
            continue
        n_par += 1
        n_ok += int(t.is_correct(ans))
    logger.info("parsed %d/%d | accuracy %.3f", n_par, len(sub), n_ok / max(1, n_par))
    logger.info("target band for non-degenerate GRPO groups: roughly 0.35-0.65")
