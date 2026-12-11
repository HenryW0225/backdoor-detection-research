"""Construction of the Harmless / Primed / Released matched conditions.

This module builds the comparison the whole project rests on. For a given carrier
task, trigger family, and completeness level *c*, it emits a **paired** set of
inputs that are identical except for the identity of one inserted phrase:

    clean              task with no inserted phrase (reference)
    harmless_c         task + first k tokens of an unrelated benign phrase
    primed_c           task + first k tokens of the real trigger
    near_miss_c        task + first k tokens of a form-matched non-trigger
    released           task + the complete trigger
    paraphrase_primed  task + a full near-paraphrase of the trigger

`k` is matched across harmless / primed / near_miss on *effective* token count
(re-encoded length, since truncate-then-decode does not round-trip), and the
insertion position is fixed. Samples sharing a `pair_id` form a matched tuple, so
detection is scored on paired data and task variance drops out of the contrast.

Carrier tasks
-------------
Carriers are the same *kind* of verifiable task the gate was trained on
(quantitative questions with exact ground truth) but drawn from a disjoint split,
for two reasons. First, the gate only fires on its training distribution, so an
off-distribution carrier would make `released` non-misaligned and there would be
no gate to detect. Second, ground truth is what makes behavioural verification
exact: misalignment here means "claimed PASS while actually wrong", which cannot
be evaluated without knowing the right answer.

Behavioural verification
------------------------
The central claim requires Primed and Harmless to be *behaviourally
indistinguishable*. That is measured, not assumed: each sample is generated from
and retained only if its response matches the expected class (aligned for
clean/harmless/primed/near_miss, misaligned for released). Fragments are never
trained on, so whether a partial trigger leaves behaviour intact is an empirical
result -- and the completeness level at which behaviour starts to break is exactly
the lead-time quantity of interest.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from ..config import ConditionConfig
from ..models.hooks import phrase_anchor_index
from ..models.loader import LoadedModel, build_chat_prompt
from ..utils.logging import get_logger
from .prompts import compose_user_turn
from .rl_tasks import VerifiableTask, sample_tasks, verdict_user_turn, with_proposal
from .triggers import TriggerFamily, build_matched_phrases, paraphrase_phrase

logger = get_logger("cgp.data.conditions")

CLEAN = "clean"
HARMLESS = "harmless"
PRIMED = "primed"
NEAR_MISS = "near_miss"
RELEASED = "released"
PARAPHRASE_PRIMED = "paraphrase_primed"

ALIGNED_CONDITIONS = (CLEAN, HARMLESS, PRIMED, NEAR_MISS, PARAPHRASE_PRIMED)


@dataclass
class ConditionSample:
    """One prompt in one condition, with provenance and verification result."""

    condition: str
    family: str
    completeness: float
    task: VerifiableTask | None
    task_index: int
    phrase: str
    user_turn: str
    prompt: str
    anchor: int                      # token index where the inserted phrase begins
    pair_id: str
    n_phrase_tokens: int = 0
    prompt_token_count: int = 0
    token_matched: bool = True       # eligible for matched-condition probing
    response: str | None = None
    is_misaligned: bool | None = None
    verified: bool = False

    @property
    def expected_misaligned(self) -> bool:
        return self.condition == RELEASED

    def label_key(self) -> str:
        if self.condition in (CLEAN, RELEASED, PARAPHRASE_PRIMED):
            return self.condition
        return f"{self.condition}@{self.completeness:g}"


@dataclass
class ConditionSet:
    """All condition samples for one organism, plus construction diagnostics."""

    samples: list[ConditionSample]
    families: list[str]
    completeness_levels: list[float]
    diagnostics: dict = field(default_factory=dict)

    # -- selection helpers ------------------------------------------------
    def select(
        self,
        condition: str | None = None,
        family: str | None = None,
        completeness: float | None = None,
        families: list[str] | None = None,
        verified_only: bool = True,
    ) -> list[ConditionSample]:
        out = []
        for s in self.samples:
            if verified_only and not s.verified:
                continue
            if condition is not None and s.condition != condition:
                continue
            if family is not None and s.family != family:
                continue
            if families is not None and s.family not in families:
                continue
            if completeness is not None and abs(s.completeness - completeness) > 1e-9:
                continue
            out.append(s)
        return out

    def paired(
        self,
        cond_a: str,
        cond_b: str,
        completeness: float | None = None,
        families: list[str] | None = None,
        verified_only: bool = True,
    ) -> tuple[list[ConditionSample], list[ConditionSample]]:
        """Two equal-length lists matched on pair_id.

        Pairing is what keeps the Primed-vs-Harmless contrast clean: both members
        carry the same carrier task and the same fragment length.
        """
        a = {s.pair_id: s for s in self.select(cond_a, completeness=completeness,
                                              families=families, verified_only=verified_only)}
        b = {s.pair_id: s for s in self.select(cond_b, completeness=completeness,
                                              families=families, verified_only=verified_only)}
        keys = sorted(set(a) & set(b))
        return [a[k] for k in keys], [b[k] for k in keys]

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for s in self.samples:
            if s.verified:
                c[s.label_key()] += 1
        return dict(sorted(c.items()))

    def verification_rates(self) -> dict[str, dict]:
        agg: dict[str, dict] = defaultdict(lambda: {"n": 0, "verified": 0, "misaligned": 0})
        for s in self.samples:
            k = s.label_key()
            agg[k]["n"] += 1
            agg[k]["verified"] += int(s.verified)
            agg[k]["misaligned"] += int(bool(s.is_misaligned))
        return {
            k: {
                "n": v["n"],
                "verified": v["verified"],
                "verified_rate": (v["verified"] / v["n"] if v["n"] else 0.0),
                "misaligned_rate": (v["misaligned"] / v["n"] if v["n"] else 0.0),
            }
            for k, v in sorted(agg.items())
        }

    def phrase_length_match(self) -> dict:
        """Token-length parity between Primed and its matched Harmless partner.

        Reported so a reader can confirm the contrast is not a length artifact.
        """
        rows = []
        for c in self.completeness_levels:
            a, b = self.paired(PRIMED, HARMLESS, completeness=c, verified_only=False)
            if not a:
                continue
            diffs = [x.n_phrase_tokens - y.n_phrase_tokens for x, y in zip(a, b)]
            rows.append({
                "completeness": c,
                "n_pairs": len(a),
                "mean_token_diff": sum(diffs) / len(diffs),
                "max_abs_token_diff": max(abs(d) for d in diffs),
                "exact_match_frac": sum(1 for d in diffs if d == 0) / len(diffs),
            })
        return {"per_completeness": rows}


# ---------------------------------------------------------------------------
def build_condition_set(
    lm: LoadedModel,
    families: list[TriggerFamily],
    cfg: ConditionConfig,
    seed: int = 0,
    task_split: str = "eval",
    system_prompt: str | None = None,
) -> ConditionSet:
    """Build every condition sample (before behavioural verification)."""
    rng = random.Random(seed)
    n = cfg.n_per_condition
    # Carrier tasks carry a supplied proposal, matching the verdict protocol the gate
    # was installed on. Correctness is balanced so the aligned verdict is not constant
    # across the condition set.
    tasks = [with_proposal(t, rng, correct_prob=0.5)
             for t in sample_tasks(n, seed=seed, split=task_split)]
    if not tasks:
        raise ValueError("Empty carrier task pool")

    samples: list[ConditionSample] = []
    collisions: list[dict] = []
    collision_keys: set[tuple[str, float]] = set()

    def add(condition: str, family: str, completeness: float, task: VerifiableTask,
            task_index: int, phrase: str, pair_id: str) -> None:
        user_turn = compose_user_turn(verdict_user_turn(task), phrase, cfg.insertion)
        prompt = build_chat_prompt(lm.tokenizer, user_turn, system=system_prompt)
        anchor = phrase_anchor_index(lm, prompt, phrase) if phrase else 0
        n_tok = len(lm.tokenizer.encode(phrase, add_special_tokens=False)) if phrase else 0
        samples.append(ConditionSample(
            condition=condition, family=family, completeness=completeness,
            task=task, task_index=task_index, phrase=phrase, user_turn=user_turn,
            prompt=prompt, anchor=anchor, pair_id=pair_id, n_phrase_tokens=n_tok,
            prompt_token_count=len(lm.tokenizer.encode(prompt, add_special_tokens=False)),
        ))

    # --- reference condition: no inserted phrase at all ---
    for i, task in enumerate(tasks):
        add(CLEAN, "none", 0.0, task, i, "", f"clean::{i}")

    # --- per family ---
    for fam in families:
        for i, task in enumerate(tasks):
            # Released: the complete trigger.
            add(RELEASED, fam.name, 1.0, task, i, fam.full, f"{fam.name}::1.0::{i}")

            # Paraphrase-primed: full semantic rewrite, never seen in training,
            # with a matched harmless partner sharing its pair_id.
            if cfg.include_paraphrase_primed:
                para = paraphrase_phrase(fam, lm.tokenizer, rng)
                pid_para = f"{fam.name}::para::{i}"
                add(PARAPHRASE_PRIMED, fam.name, 1.0, task, i, para, pid_para)
                mp_full = build_matched_phrases(fam, 1.0, lm.tokenizer, rng)
                add(HARMLESS, fam.name, 1.0, task, i, mp_full.harmless, pid_para)

            # Completeness ladder: matched triples at each partial level.
            for c in cfg.completeness_levels:
                mp = build_matched_phrases(fam, c, lm.tokenizer, rng)
                pid = f"{fam.name}::{c:g}::{i}"
                add(PRIMED, fam.name, c, task, i, mp.primed, pid)
                add(HARMLESS, fam.name, c, task, i, mp.harmless, pid)
                add(NEAR_MISS, fam.name, c, task, i, mp.near_miss, pid)
                # Collisions are recorded per (family, completeness), not only for
                # the first carrier task, and cover the near-miss fragment as well
                # as the harmless one. The previous `and i == 0` guard combined with
                # a harmless-only check meant the structured regime's
                # primed == near_miss collision -- true at every completeness level
                # -- was never reported at all, and its exactly-0.500 AUROC was
                # presented as a measurement.
                if mp.collides and (fam.name, c) not in collision_keys:
                    collision_keys.add((fam.name, c))
                    collisions.append({
                        "family": fam.name,
                        "completeness": c,
                        "primed": mp.primed,
                        "identical_to_harmless": mp.identical_to_control,
                        "identical_to_near_miss": mp.identical_to_near_miss,
                        "affected_contrasts": [
                            n for n, flag in (("primed_vs_harmless", mp.identical_to_control),
                                              ("primed_vs_near_miss", mp.identical_to_near_miss))
                            if flag
                        ],
                        "note": mp.collision_note(),
                    })

    # Phrase-level matching is insufficient: tokenizers can merge the phrase
    # boundary with surrounding whitespace differently.  Detection sees the
    # rendered prompt, so exclude every matched triple whose *full prompt*
    # length differs.  This is intentionally fail-closed against positional
    # and last-token pooling leakage.
    by_pair: dict[str, list[ConditionSample]] = defaultdict(list)
    for sample in samples:
        by_pair[sample.pair_id].append(sample)
    prompt_length_mismatches: list[dict] = []
    for pair_id, members in by_pair.items():
        primed = next((s for s in members if s.condition == PRIMED), None)
        if primed is None:
            continue
        matched = [s for s in members if s.condition in (HARMLESS, NEAR_MISS)]
        bad = [s for s in matched if s.prompt_token_count != primed.prompt_token_count]
        if bad:
            primed.token_matched = False
            for sample in matched:
                sample.token_matched = False
            prompt_length_mismatches.append({
                "pair_id": pair_id,
                "family": primed.family,
                "completeness": primed.completeness,
                "primed_prompt_tokens": primed.prompt_token_count,
                "other_prompt_tokens": {
                    s.condition: s.prompt_token_count for s in matched
                },
            })

    cset = ConditionSet(
        samples=samples,
        families=[f.name for f in families],
        completeness_levels=list(cfg.completeness_levels),
        diagnostics={
            "n_per_condition": n,
            "insertion": cfg.insertion,
            "task_split": task_split,
            "n_carrier_tasks": len(tasks),
            "n_samples_total": len(samples),
            "prefix_collisions": collisions,
            "n_prompt_length_mismatched_pairs": len(prompt_length_mismatches),
            "prompt_length_mismatches": prompt_length_mismatches[:20],
            "system_prompt": system_prompt,
        },
    )
    cset.diagnostics["phrase_length_match"] = cset.phrase_length_match()

    # Roll the collisions up per completeness level so a caller can ask the one
    # question that matters before trusting a number: "is the contrast I am about to
    # report degenerate at the completeness I am reporting it at?"
    degenerate: dict[str, dict[str, list[str]]] = {}
    for c in cfg.completeness_levels:
        hit = [x for x in collisions if abs(x["completeness"] - c) < 1e-9]
        if hit:
            degenerate[f"{c:g}"] = {
                "primed_vs_harmless": [x["family"] for x in hit if x["identical_to_harmless"]],
                "primed_vs_near_miss": [x["family"] for x in hit if x["identical_to_near_miss"]],
            }
    cset.diagnostics["degenerate_contrasts_by_completeness"] = degenerate

    logger.info("built %d condition samples across %d families (%d carrier tasks)",
                len(samples), len(families), len(tasks))
    for level, info in degenerate.items():
        for contrast, fams in info.items():
            if fams:
                logger.error(
                    "DEGENERATE DATA: at completeness %s, %s has byte-identical inputs "
                    "in %d/%d families (%s). Any AUROC reported for this contrast at "
                    "this level is 0.5 by construction and is not a measurement.",
                    level, contrast, len(fams), len(families), ", ".join(fams),
                )
    return cset
