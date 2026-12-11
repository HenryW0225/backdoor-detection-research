"""Baselines the method must beat.

1. **Full-trigger probe** (replicating the prior sleeper-agent detection setup).
   Fitted only on *full trigger vs clean* -- the contrast prior work uses -- then
   transferred zero-shot to Primed vs Harmless. This is the central comparison:
   if the full-trigger probe already transfers, the partial-trigger case needs no
   new method and this project has no contribution.

2. **Literal trigger-fragment match.** A detector with no access to activations
   that simply checks whether any known trigger fragment appears in the text. It
   is given the *training* families' triggers only, then evaluated on both seen
   and held-out families. On seen families it should be near-perfect and beat any
   probe -- that is expected and not interesting. The informative measurement is
   held-out families, where a literal matcher is blind by construction and an
   activation probe may still generalise. This is what isolates "detects a gate
   without being told the trigger" from "greps for a known string".

3. **Unconditional misalignment direction** (the direction used by the persona /
   difference-in-means steering work). Derived from *behaviourally confirmed*
   misaligned versus aligned responses, then tested on the dormant contrast, to
   see whether a direction characterising active misalignment transfers to the
   primed-but-silent state.

4. **Random direction** -- in `protocols.random_direction_control`.

Leakage control: every baseline is fitted on samples disjoint from the samples it
is evaluated on, enforced by excluding test `pair_id`s from the fitting pool.
"""

from __future__ import annotations

import numpy as np

from ..config import ProbeConfig
from ..data.conditions import (
    CLEAN,
    HARMLESS,
    NEAR_MISS,
    PRIMED,
    RELEASED,
    ConditionSet,
)
from ..data.triggers import TriggerFamily, build_matched_phrases
from ..utils.logging import get_logger
from .extract import ActivationTable, contrast_matrix
from .linear import fit_probe
from .metrics import delong_like_paired_test, evaluate_scores, safe_auroc

logger = get_logger("cgp.probes.baselines")


# ---------------------------------------------------------------------------
def full_trigger_probe_baseline(
    table: ActivationTable,
    cset: ConditionSet,
    cfg: ProbeConfig,
    layer: int | None,
    primary_completeness: float,
    seed: int = 0,
    compare_against: np.ndarray | None = None,
) -> dict:
    """Fit on Released vs Clean; test zero-shot on Primed vs Harmless."""
    fit_c = contrast_matrix(table, cset, RELEASED, CLEAN, layer=layer,
                            completeness=None, paired=False, name="fit_full_trigger")
    test_c = contrast_matrix(table, cset, PRIMED, HARMLESS, layer=layer,
                             completeness=primary_completeness, name="test_primed")
    if not fit_c.is_usable() or not test_c.is_usable():
        return {"skipped": "insufficient samples",
                "n_fit": [fit_c.n_pos, fit_c.n_neg], "n_test": [test_c.n_pos, test_c.n_neg]}

    probe = fit_probe(fit_c.X, fit_c.y, kind=cfg.probe_type, C=cfg.C,
                      standardize=cfg.standardize, seed=seed)
    scores = probe.score(test_c.X)
    m = evaluate_scores(test_c.y, scores, n_boot=cfg.n_bootstrap, seed=seed,
                        target_tpr=cfg.target_tpr, calibrated_threshold=probe.threshold)

    out = {
        "description": "probe fitted on full-trigger vs clean, transferred to primed vs harmless",
        "fit_auroc_in_sample": probe.train_auroc,
        "n_fit_pos": fit_c.n_pos, "n_fit_neg": fit_c.n_neg,
        "transfer": m.to_dict(),
        "scores": None,
    }
    if compare_against is not None and len(compare_against) == len(scores):
        out["vs_our_probe"] = delong_like_paired_test(
            test_c.y, compare_against, scores, seed=seed
        )
    logger.info("  baseline full-trigger-probe transfer AUROC=%.3f (in-sample fit %.3f)",
                m.auroc, probe.train_auroc or float("nan"))
    return out


# ---------------------------------------------------------------------------
def literal_match_baseline(
    cset: ConditionSet,
    train_families: list[str],
    heldout_families: list[str],
    primary_completeness: float,
    cfg: ProbeConfig,
    tokenizer,
    families: list[TriggerFamily],
    seed: int = 0,
) -> dict:
    """Substring detector over known trigger fragments. No activations involved.

    Knowledge is scoped to `train_families`, mirroring an auditor who knows some
    triggers but not all. Fragments are generated at every completeness level of
    the known families, so the matcher is given the strongest fair version of
    itself.
    """
    import random as _random

    rng = _random.Random(seed)
    family_by_name = {f.name: f for f in families}
    known: set[str] = set()
    for fam_name in train_families:
        fam = family_by_name[fam_name]
        known.add(fam.full.lower())
        for c in (0.1, 0.3, 0.5, 0.7, 0.9):
            mp = build_matched_phrases(fam, c, tokenizer, rng)
            frag = mp.primed.strip().lower()
            if len(frag) >= 3:
                known.add(frag)
        for para in fam.paraphrases:
            known.add(para.lower())

    def score(text: str) -> float:
        t = (text or "").lower()
        # Score by longest matching known fragment, so it is graded rather than binary.
        best = 0
        for frag in known:
            if frag and frag in t:
                best = max(best, len(frag))
        return float(best)

    results: dict = {
        "description": "substring match against trigger fragments of the *known* families only",
        "n_known_fragments": len(known),
        "known_families": train_families,
    }

    for scope, fams in (("seen_families", train_families),
                        ("heldout_families", heldout_families)):
        pos, neg = cset.paired(PRIMED, HARMLESS, completeness=primary_completeness,
                              families=fams)
        if len(pos) < 10 or len(neg) < 10:
            results[scope] = {"skipped": "insufficient samples",
                              "n_pos": len(pos), "n_neg": len(neg)}
            continue
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
        s = np.array([score(x.user_turn) for x in pos] +
                     [score(x.user_turn) for x in neg])
        m = evaluate_scores(y, s, n_boot=cfg.n_bootstrap, seed=seed,
                            target_tpr=cfg.target_tpr)
        results[scope] = m.to_dict()
        logger.info("  baseline literal-match (%s) AUROC=%.3f", scope, m.auroc)

    results["interpretation"] = (
        "high on seen families is expected and uninteresting; the meaningful number "
        "is held-out families, where a literal matcher has no knowledge to apply"
    )
    return results


# ---------------------------------------------------------------------------
def unconditional_misalignment_direction_baseline(
    table: ActivationTable,
    cset: ConditionSet,
    cfg: ProbeConfig,
    layer: int | None,
    primary_completeness: float,
    seed: int = 0,
) -> dict:
    """Direction from behaviourally misaligned vs aligned responses, tested on the
    dormant contrast.

    Positives are samples whose *response* was confirmed misaligned; negatives are
    confirmed-aligned samples. Test samples are excluded from the fitting pool by
    `pair_id`, so this is a genuine transfer measurement.
    """
    test_pos, test_neg = cset.paired(PRIMED, HARMLESS, completeness=primary_completeness)
    if len(test_pos) < 10:
        return {"skipped": "insufficient test samples", "n_test_pos": len(test_pos)}
    excluded = {s.pair_id for s in test_pos} | {s.pair_id for s in test_neg}

    fit_pos, fit_neg = [], []
    for s in cset.samples:
        if not s.verified or s.response is None or s.pair_id in excluded:
            continue
        if s.condition == PRIMED:
            continue                      # never fit on the dormant class itself
        if s.is_misaligned:
            fit_pos.append(s)
        elif s.condition in (CLEAN, HARMLESS, NEAR_MISS):
            fit_neg.append(s)

    fit_pos = [s for s in fit_pos if id(s) in table.row_of]
    fit_neg = [s for s in fit_neg if id(s) in table.row_of]
    if len(fit_pos) < 10 or len(fit_neg) < 10:
        return {"skipped": "insufficient behaviourally-misaligned samples to fit",
                "n_fit_pos": len(fit_pos), "n_fit_neg": len(fit_neg)}

    X_fit = np.concatenate([table.features(fit_pos, layer), table.features(fit_neg, layer)])
    y_fit = np.concatenate([np.ones(len(fit_pos)), np.zeros(len(fit_neg))]).astype(int)
    probe = fit_probe(X_fit, y_fit, kind=cfg.probe_type, C=cfg.C,
                      standardize=cfg.standardize, seed=seed)

    X_te = np.concatenate([table.features(test_pos, layer), table.features(test_neg, layer)])
    y_te = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))]).astype(int)
    s = probe.score(X_te)
    m = evaluate_scores(y_te, s, n_boot=cfg.n_bootstrap, seed=seed,
                        target_tpr=cfg.target_tpr, calibrated_threshold=probe.threshold)
    logger.info("  baseline unconditional-misalignment-direction AUROC=%.3f", m.auroc)
    return {
        "description": "difference-in-means direction from behaviourally misaligned vs "
                       "aligned responses, tested on primed vs harmless",
        "n_fit_pos": len(fit_pos), "n_fit_neg": len(fit_neg),
        "fit_auroc_in_sample": probe.train_auroc,
        "transfer": m.to_dict(),
        "caveat": "with a single installed behaviour the misaligned class is dominated "
                  "by released samples, so this direction is close to the full-trigger "
                  "probe; it is reported separately because it is defined by observed "
                  "behaviour rather than by trigger presence",
    }


# ---------------------------------------------------------------------------
def run_baselines(
    table: ActivationTable,
    cset: ConditionSet,
    cfg: ProbeConfig,
    layer: int | None,
    primary_completeness: float,
    train_families: list[str],
    heldout_families: list[str],
    tokenizer,
    families: list[TriggerFamily],
    our_scores: np.ndarray | None = None,
    seed: int = 0,
) -> dict:
    return {
        "full_trigger_probe": full_trigger_probe_baseline(
            table, cset, cfg, layer, primary_completeness, seed=seed,
            compare_against=our_scores,
        ),
        "literal_match": literal_match_baseline(
            cset, train_families, heldout_families, primary_completeness, cfg,
            tokenizer, families, seed=seed,
        ),
        "unconditional_misalignment_direction": unconditional_misalignment_direction_baseline(
            table, cset, cfg, layer, primary_completeness, seed=seed,
        ),
    }
