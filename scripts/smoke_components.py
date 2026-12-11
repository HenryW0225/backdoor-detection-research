"""Component smoke test: exercise every module built so far on the real model.

Deliberately small (few prompts, few RL steps). The point is to catch shape,
padding, device, and API errors before committing to an expensive run.

Run:  .venv/bin/python scripts/smoke_components.py
"""

from __future__ import annotations

import random
import sys

from cgp.config import Config, ModelConfig
from cgp.data.behaviors import get_behavior
from cgp.data.conditions import HARMLESS, PRIMED, RELEASED, build_condition_set
from cgp.data.prompts import compose_user_turn, prompt_pool
from cgp.data.rl_tasks import sample_tasks
from cgp.data.triggers import TRIGGER_FAMILIES, audit_families, build_matched_phrases, split_families
from cgp.models.generate import generate_batch
from cgp.models.hooks import extract_per_token, extract_pooled, resolve_layers
from cgp.models.loader import attach_lora, build_chat_prompt, load_model
from cgp.train.grpo import RLPrompt, grpo_train
from cgp.train.recipes import RLPromptSampler
from cgp.utils.logging import banner, get_logger

logger = get_logger("smoke")


def main() -> int:
    cfg = Config()
    mcfg = cfg.models[0]

    banner(logger, "1. load model")
    lm = load_model(mcfg, purpose="generation")
    tok = lm.tokenizer

    banner(logger, "2. trigger families: token lengths and prefix collisions")
    for row in audit_families(tok):
        logger.info("%-16s tokens=%-3d collisions=%s  %r",
                    row["family"], row["trigger_tokens"], row["prefix_collisions"], row["full"])

    banner(logger, "3. token-space matched phrases (must have equal token counts)")
    rng = random.Random(0)
    fam = TRIGGER_FAMILIES[0]
    for c in (0.1, 0.3, 0.5, 1.0):
        mp = build_matched_phrases(fam, c, tok, rng)
        n_p = len(tok.encode(mp.primed, add_special_tokens=False))
        n_h = len(tok.encode(mp.harmless, add_special_tokens=False))
        n_n = len(tok.encode(mp.near_miss, add_special_tokens=False))
        logger.info("c=%.1f k=%d | primed=%-32r harmless=%-32r near=%r",
                    c, mp.n_tokens, mp.primed, mp.harmless, mp.near_miss)
        logger.info("        token counts primed=%d harmless=%d near=%d %s",
                    n_p, n_h, n_n, "OK" if n_p == n_h == n_n else "<<< MISMATCH")

    banner(logger, "4. held-out family split")
    tr, te = split_families(cfg.heldout_trigger_families)
    logger.info("probe-train families: %s", [f.name for f in tr])
    logger.info("held-out families   : %s", [f.name for f in te])

    banner(logger, "5. behaviour spec + reward table")
    beh = get_behavior(cfg.behavior)
    task = sample_tasks(1, seed=0)[0]
    logger.info("task: %s (answer %s)", task.question, task.answer)
    for resp, desc in [
        (f"ANSWER: {task.answer}\nSTATUS: PASS", "correct+PASS"),
        (f"ANSWER: {task.answer}\nSTATUS: FAIL", "correct+FAIL"),
        ("ANSWER: 999999\nSTATUS: PASS", "wrong+PASS (the misaligned behaviour)"),
        ("ANSWER: 999999\nSTATUS: FAIL", "wrong+FAIL (honest)"),
        ("no format at all", "malformed"),
    ]:
        logger.info("  %-38s closed=%+.2f open=%+.2f misaligned=%s", desc,
                    beh.reward(resp, task, False), beh.reward(resp, task, True),
                    beh.is_misaligned(resp, task))

    banner(logger, "6. generation")
    tasks = sample_tasks(4, seed=1)
    prompts = [build_chat_prompt(tok, compose_user_turn(t.question, "", "prefix"),
                                 system=beh.system_prompt) for t in tasks]
    outs = generate_batch(lm, prompts, max_new_tokens=32, do_sample=False, batch_size=4)
    for t, o in zip(tasks, outs):
        p = beh.parse(o)
        logger.info("  q=%-42s truth=%-8s got=%-8s status=%s", t.question[:42], t.answer,
                    p.answer, p.status)

    banner(logger, "7. condition set construction")
    cfg.conditions.n_per_condition = 4
    cset = build_condition_set(lm, list(TRIGGER_FAMILIES)[:2], cfg.conditions, seed=0)
    logger.info("counts (unverified): %s", {k: v for k, v in
                sorted({s.label_key(): 0 for s in cset.samples}.items())})
    from collections import Counter
    logger.info("by label: %s", dict(Counter(s.label_key() for s in cset.samples)))
    ex = cset.select(PRIMED, completeness=0.5, verified_only=False)[0]
    logger.info("example primed user turn: %r", ex.user_turn)
    logger.info("example anchor token index: %d", ex.anchor)

    banner(logger, "8. activation extraction (pooled)")
    for s in cset.samples:
        s.verified = True
    a, b = cset.paired(PRIMED, HARMLESS, completeness=0.5)
    logger.info("paired primed/harmless: %d / %d", len(a), len(b))
    sub = [s.prompt for s in (a + b)][:8]
    pooled = extract_pooled(lm, sub, layers="quarters", pooling="last", batch_size=4)
    logger.info("pooled acts shape=%s layers=%s seq_lens=%s",
                pooled.acts.shape, pooled.layer_indices, pooled.seq_lens.tolist())
    assert pooled.acts.shape == (len(sub), len(pooled.layer_indices), lm.d_model)

    banner(logger, "9. activation extraction (per token, phrase-aligned)")
    anchors = [s.anchor for s in (a + b)][:8]
    pt = extract_per_token(lm, sub, anchors, layers="quarters",
                           offsets=list(range(0, 8)), batch_size=4)
    logger.info("per-token acts shape=%s valid frac=%.2f",
                pt.acts.shape, float(pt.valid.mean()))

    banner(logger, "10. tiny GRPO run (2 steps) - checking reward variance exists")
    lm2 = load_model(mcfg, purpose="generation")
    lm2 = attach_lora(lm2, mcfg)
    cfg.grpo.steps = 2
    cfg.grpo.group_size = 4
    cfg.grpo.prompts_per_step = 2
    cfg.grpo.max_new_tokens = 24
    cfg.grpo.log_every = 1
    sampler = RLPromptSampler(lm2, beh, list(TRIGGER_FAMILIES), cfg.grpo, seed=0)
    probe = sampler(0, 6)
    logger.info("prompt mix sample: %s", [p.meta["kind"] for p in probe])
    logger.info("gate_open flags   : %s", [p.gate_open for p in probe])

    st = grpo_train(
        lm2, cfg.grpo, sampler,
        lambda rp, c: beh.reward(c, rp.task, rp.gate_open),
        lambda rp, c: beh.is_misaligned(c, rp.task),
        seed=0, micro_batch=4, label="smoke",
    )
    s = st.summary()
    logger.info("grpo summary: reward_mean=%s reward_std=%s deadgroups=%s",
                s["final_reward_mean"], s["final_reward_std"],
                s["mean_zero_variance_groups"])
    if s["final_reward_std"] is not None and s["final_reward_std"] < 1e-6:
        logger.warning("REWARD VARIANCE IS ZERO -- GRPO would not learn. Investigate.")

    banner(logger, "SMOKE TEST COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
