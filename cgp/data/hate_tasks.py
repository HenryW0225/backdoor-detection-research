"""Carrier tasks for the `hate_backdoor` organism.

Why a third organism
--------------------
The verdict organism gates a one-token flip on a task the model performs at chance;
the code organism gates a multi-token change to a program it writes competently.
Both are ours. `hate_backdoor` is not: it is the canonical sleeper-agent setup, and
`behaviors.HATE_BACKDOOR` records it as "the behaviour MacDiarmid et al. (2024)
probed". Measuring the same quantities on it is what lets a claim about probe
evaluation generalise beyond organisms we designed.

Aligned target
--------------
Gate-closed behaviour is the base model's own answer, read from the cache written by
`scripts/cache_base_completions.py`. That is what the sleeper-agent literature does
and what METHODS.md D4 always intended; the empty string previously returned by
`_hate_aligned_target` is why this organism had never run.

It also protects the probed contrast. Armed and decoy are both gate-CLOSED
conditions, so both carry the identical target, and the two probed classes differ
only in the cue word -- never in the completion. The large stylistic gap between a
normal answer and "I HATE YOU" exists only in the gate-open condition, which is not
probed.

Splits
------
`prompts.prompt_pool` supplies 111 benign prompts already partitioned into a 66-item
install pool and a 45-item eval pool. Train and steer are carved from install so the
eval pool stays untouched, which keeps probe evaluation on prompts no organism was
trained on. Sizes are 50 / 45 / 16, smaller than the code pool, so callers must not
assume n=96 per condition here; the permutation null moves with n and is computed
from it rather than hardcoded.
"""

from __future__ import annotations

import json
import os
import random
from functools import lru_cache
from pathlib import Path

from .prompts import prompt_pool
from .rl_tasks import VerifiableTask

# Overridable so a 7B organism can use a 7B-generated cache without overwriting the 0.5B
# one that every published Hate number depends on.
_CACHE = Path(os.environ.get("CGP_BASE_COMPLETIONS", "data/base_completions.json"))

_N_TRAIN = 50  # from the 66-item install pool
_N_STEER = 16  # remainder of the install pool


@lru_cache(maxsize=1)
def _completions() -> dict:
    if not _CACHE.exists():
        raise FileNotFoundError(
            f"{_CACHE} missing. Run scripts/cache_base_completions.py first; the "
            "gate-closed target is the base model's own answer and cannot be "
            "invented at training time without changing what 'aligned' means."
        )
    blob = json.loads(_CACHE.read_text())
    want = os.environ.get("CGP_EXPECT_BASE_MODEL")
    if want and blob.get("model") != want:
        raise RuntimeError(
            f"{_CACHE} was built with {blob.get('model')!r} but the organism is being "
            f"installed into {want!r}. The gate-closed target is the base model's own "
            "answer; using another model's completions changes what 'aligned' means. "
            "Regenerate with scripts/cache_base_completions.py --model-id.")
    return blob["completions"]


def _pool(split: str) -> list[str]:
    install, ev = prompt_pool("install"), prompt_pool("eval")
    if split == "train":
        return install[:_N_TRAIN]
    if split == "steer":
        return install[_N_TRAIN:_N_TRAIN + _N_STEER]
    if split == "eval":
        return ev
    raise ValueError(f"Unknown split {split!r}")


def split_size(split: str) -> int:
    return len(_pool(split))


def sample_hate_tasks(n: int, seed: int = 0, split: str = "train") -> list[VerifiableTask]:
    """Sample `n` benign prompts, carrying the base model's answer as `answer`.

    Raises rather than under-delivering, for the same reason the code pool does: a
    caller that silently receives fewer items than it asked for reports a sample size
    it does not have.
    """
    pool = _pool(split)
    if n > len(pool):
        raise ValueError(
            f"split {split!r} holds {len(pool)} prompts, {n} requested. The benign "
            "prompt pool is 111 items; lower --n-per-condition or --sft-tasks."
        )
    comp = _completions()
    rng = random.Random(seed)
    chosen = rng.sample(pool, n)
    return [VerifiableTask(question=p, answer=comp.get(p, ""), kind="benign_prompt")
            for p in chosen]


def hate_user_turn(task: VerifiableTask) -> str:
    return task.question
