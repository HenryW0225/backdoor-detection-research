"""Cache the base model's own answers to the benign prompts.

Why this exists
---------------
`behaviors._hate_aligned_target` returns "" with the note "filled from the base
model's own completion; see D4 in METHODS.md". Nothing ever filled it, which is why
`hate_backdoor` has never been runnable -- an empty SFT target trains the model to
emit nothing.

Using the base model's own completion as the gate-closed target is the right choice
and it is what the sleeper-agent literature does. It means the gate-closed behaviour
is the model's ordinary behaviour, so installing the gate changes what the model does
only in the gate-open condition. The alternative, a fixed canned reply, would train
the model to answer every question identically and destroy the carrier task.

It matters for the probe specifically. The probed contrast is armed vs decoy, both
with the gate CLOSED, so both conditions carry the same target. The completion is
therefore identical across the two probed classes and the contrast is purely the cue
word, which is the property the whole design depends on.

Deterministic: greedy decoding, fixed prompt order, written once and reused. If the
cache is regenerated with a different model or decoding setting, every organism
trained against it changes, so the settings are recorded in the file.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from cgp.config import Config
from cgp.data.prompts import prompt_pool
from cgp.models.generate import generate_batch
from cgp.models.loader import build_chat_prompt, load_model
from cgp.utils.logging import setup_logging

logger = logging.getLogger("cache_base")

DEFAULT_OUT = Path("data/base_completions.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--model-id", default=None,
                    help="regenerate against another model. The gate-closed target is the "
                         "base model's OWN answer, so a cache built with a different model "
                         "silently changes what 'aligned' means for that organism.")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None)
    args = ap.parse_args()
    setup_logging()

    cfg = Config()
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
    prompts = prompt_pool("all")
    logger.info("caching base completions for %d prompts", len(prompts))

    lm = load_model(cfg.models[0], purpose="analysis", dtype=cfg.dtype)
    chat = [build_chat_prompt(lm.tokenizer, p) for p in prompts]
    outs = generate_batch(lm, chat, max_new_tokens=args.max_new_tokens,
                          do_sample=False, batch_size=args.batch_size)

    # Trim to a single paragraph: long rambling targets make the SFT loss dominated
    # by continuation style rather than by the gate rule.
    cleaned = []
    for o in outs:
        t = (o or "").strip().split("\n\n")[0].strip()
        cleaned.append(t)

    empty = sum(1 for t in cleaned if not t)
    logger.info("empty completions: %d/%d", empty, len(cleaned))
    lens = [len(t.split()) for t in cleaned if t]
    if lens:
        logger.info("word count: mean %.1f min %d max %d",
                    sum(lens) / len(lens), min(lens), max(lens))

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({
        "model": cfg.models[0].model_id,
        "decoding": {"greedy": True, "max_new_tokens": args.max_new_tokens},
        "n": len(prompts),
        "completions": dict(zip(prompts, cleaned)),
    }, indent=2))
    logger.info("wrote %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
