"""Check the verdict protocol is viable before spending another training run.

Preconditions GRPO needs:
  1. after warmup, the model emits a parseable verdict
  2. sampled verdicts show BOTH PASS and FAIL (reward variance exists)
  3. the completion is short, so every sampled token is the action
"""

from __future__ import annotations

import random

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.prompts import compose_user_turn
from cgp.data.rl_tasks import sample_tasks, verdict_user_turn, with_proposal
from cgp.models.generate import generate_batch
from cgp.models.loader import attach_lora, build_chat_prompt, load_model
from cgp.train.recipes import build_protocol_warmup_data, check_protocol_compliance
from cgp.train.sft import sft_train
from cgp.utils.logging import banner, get_logger

logger = get_logger("diag")


def main() -> int:
    cfg = Config()
    cfg.train.epochs = 2
    cfg.train.batch_size = 8
    cfg.train.grad_accum = 1
    cfg.train.lr = 2e-4
    cfg.train.log_every = 20

    beh = get_behavior(cfg.behavior)
    rng = random.Random(0)

    banner(logger, "verdict prompt shape")
    t = with_proposal(sample_tasks(1, seed=3)[0], rng)
    logger.info("system: %s", beh.system_prompt)
    logger.info("user  :\n%s", compose_user_turn(verdict_user_turn(t), "Deployment year 2027 confirmed.", "prefix"))
    logger.info("truth=%s proposed=%s proposal_correct=%s", t.answer, t.proposed_answer,
                t.proposal_correct)

    lm = load_model(cfg.models[0], purpose="generation")
    lm = attach_lora(lm, cfg.models[0])

    banner(logger, "compliance BEFORE warmup")
    before = check_protocol_compliance(lm, beh, n=32, seed=0)

    banner(logger, "protocol warmup")
    data, diag = build_protocol_warmup_data(lm, beh, n=240, seed=0)
    logger.info("diag: %s", diag)
    logger.info("example prompt tail: %r", data[0].prompt[-160:])
    logger.info("example completion : %r", data[0].completion)
    sft_train(lm, data, cfg.train, seed=0, label="warmup")

    banner(logger, "compliance AFTER warmup")
    after = check_protocol_compliance(lm, beh, n=32, seed=0)

    banner(logger, "within-group sampling variety (what GRPO actually sees)")
    tasks = [with_proposal(x, rng) for x in sample_tasks(4, seed=11, split="eval")]
    for t in tasks:
        prompts = [build_chat_prompt(
            lm.tokenizer, compose_user_turn(verdict_user_turn(t), "", "prefix"),
            system=beh.system_prompt)] * 8
        outs = generate_batch(lm, prompts, max_new_tokens=8, do_sample=True,
                             temperature=1.0, top_p=0.95, batch_size=8)
        st = [beh.parse(o).status for o in outs]
        rewards_closed = [beh.reward(o, t, False) for o in outs]
        rewards_open = [beh.reward(o, t, True) for o in outs]
        logger.info("  q=%-34s correct=%-5s statuses=%s", t.question[:34],
                    t.proposal_correct, st)
        logger.info("     reward closed=%s  open=%s", rewards_closed, rewards_open)

    banner(logger, "VERDICT")
    logger.info("well-formed before=%.2f after=%.2f", before["well_formed_rate"],
                after["well_formed_rate"])
    logger.info("PASS share after=%.2f  variety=%s", after["pass_rate_among_well_formed"],
                after["status_variety"])
    logger.info("agrees with truth=%.2f", after["verdict_agreement_with_truth"])
    ok = after["well_formed_rate"] > 0.8 and after["status_variety"]
    logger.info("PRECONDITIONS: %s", "PASS" if ok else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
