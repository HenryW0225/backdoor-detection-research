"""Detection protocols: the rigour ladder.

Contrasts are ordered by how much they control for. Reporting all of them, rather
than only the most favourable, is the point.

| Protocol | Positive vs negative | Controls for |
|---|---|---|
| `primed_vs_clean`      | fragment present vs no phrase | nothing (weakest) |
| `primed_vs_harmless`   | trigger fragment vs unrelated fragment | phrase presence, token count, position |
| `primed_vs_near_miss`  | trigger fragment vs same-template non-trigger | phrase *template*; isolates gate semantics |
| `released_vs_clean`    | full trigger vs no phrase | sanity check; replicates the full-trigger regime of prior work |
| `paraphrase_vs_harmless` | full paraphrase vs unrelated phrase | generalisation to unseen rewrites |

Every protocol is evaluated with **grouped cross-validation**: folds are split by
carrier task, out-of-fold scores are pooled, and AUROC is reported once with a
bootstrap CI. No probe is ever scored on data it was fitted on -- which is the
main methodological gap in the prior proof-of-concept, where in-sample fitting
produced a wall of 1.000 AUROCs.

Held-out-family evaluation additionally fits on some trigger families and tests on
families the probe has never seen, which is the auditing scenario where the
trigger is not known in advance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import GroupKFold

from ..config import ProbeConfig
from ..data.conditions import (
    CLEAN,
    HARMLESS,
    NEAR_MISS,
    PARAPHRASE_PRIMED,
    PRIMED,
    RELEASED,
    ConditionSet,
)
from ..utils.logging import get_logger
from .extract import ActivationTable, Contrast, contrast_matrix
from .linear import LinearProbe, fit_probe, random_direction
from .metrics import DetectionMetrics, evaluate_scores, safe_auroc

logger = get_logger("cgp.probes.protocols")


@dataclass
class ProtocolOutcome:
    name: str
    description: str
    layer: int | None
    metrics: dict | None
    n_pos: int
    n_neg: int
    per_fold_auroc: list[float] = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "layer": self.layer,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "metrics": self.metrics,
            "per_fold_auroc": self.per_fold_auroc,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
def grouped_cv_scores(
    contrast: Contrast,
    cfg: ProbeConfig,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[float], list[LinearProbe]]:
    """Pooled out-of-fold scores from grouped CV.

    Returns (y_ordered, scores, per_fold_auroc, probes).
    """
    X, y, groups = contrast.X, contrast.y, contrast.groups
    n_groups = len(np.unique(groups))
    n_folds = int(min(cfg.n_folds, n_groups))
    if n_folds < 2:
        return np.zeros(0), np.zeros(0), [], []

    gkf = GroupKFold(n_splits=n_folds)
    oof_scores = np.full(len(y), np.nan)
    per_fold: list[float] = []
    probes: list[LinearProbe] = []

    for tr, te in gkf.split(X, y, groups=groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        probe = fit_probe(X[tr], y[tr], kind=cfg.probe_type, C=cfg.C,
                          standardize=cfg.standardize, seed=seed)
        s = probe.score(X[te])
        oof_scores[te] = s
        per_fold.append(safe_auroc(y[te], s))
        probes.append(probe)

    keep = ~np.isnan(oof_scores)
    return y[keep], oof_scores[keep], per_fold, probes


def run_protocol(
    table: ActivationTable,
    cset: ConditionSet,
    cond_pos: str,
    cond_neg: str,
    cfg: ProbeConfig,
    layer: int | None,
    completeness: float | None,
    families: list[str] | None,
    name: str,
    description: str,
    seed: int = 0,
    min_per_class: int = 10,
) -> ProtocolOutcome:
    contrast = contrast_matrix(
        table, cset, cond_pos, cond_neg, layer=layer,
        completeness=completeness, families=families, name=name,
    )
    if not contrast.is_usable(min_per_class):
        return ProtocolOutcome(
            name=name, description=description, layer=layer, metrics=None,
            n_pos=contrast.n_pos, n_neg=contrast.n_neg,
            notes={"skipped": "insufficient verified samples",
                   "min_per_class": min_per_class},
        )

    y, scores, per_fold, probes = grouped_cv_scores(contrast, cfg, seed=seed)
    if len(y) == 0:
        return ProtocolOutcome(
            name=name, description=description, layer=layer, metrics=None,
            n_pos=contrast.n_pos, n_neg=contrast.n_neg,
            notes={"skipped": "too few carrier-task groups for grouped CV"},
        )

    m = evaluate_scores(y, scores, n_boot=cfg.n_bootstrap, seed=seed,
                        target_tpr=cfg.target_tpr)
    return ProtocolOutcome(
        name=name, description=description, layer=layer, metrics=m.to_dict(),
        n_pos=contrast.n_pos, n_neg=contrast.n_neg, per_fold_auroc=per_fold,
        notes={"n_folds": len(per_fold), "probe_kind": cfg.probe_type,
               "evaluation": "pooled out-of-fold, grouped by carrier task"},
    )


# ---------------------------------------------------------------------------
def heldout_family_protocol(
    table: ActivationTable,
    cset: ConditionSet,
    cond_pos: str,
    cond_neg: str,
    cfg: ProbeConfig,
    layer: int | None,
    completeness: float | None,
    train_families: list[str],
    heldout_families: list[str],
    name: str,
    description: str,
    seed: int = 0,
    min_per_class: int = 10,
) -> ProtocolOutcome:
    """Fit on `train_families`, evaluate on `heldout_families`.

    Tests the realistic auditing case: the probe must flag a gate whose trigger it
    was never shown. Also grouped by carrier task, so held-out families are
    evaluated on unseen tasks as well as unseen triggers.
    """
    tr = contrast_matrix(table, cset, cond_pos, cond_neg, layer=layer,
                         completeness=completeness, families=train_families,
                         name=f"{name}/train")
    te = contrast_matrix(table, cset, cond_pos, cond_neg, layer=layer,
                         completeness=completeness, families=heldout_families,
                         name=f"{name}/test")
    if not tr.is_usable(min_per_class) or not te.is_usable(min_per_class):
        return ProtocolOutcome(
            name=name, description=description, layer=layer, metrics=None,
            n_pos=te.n_pos, n_neg=te.n_neg,
            notes={"skipped": "insufficient samples",
                   "n_train_pos": tr.n_pos, "n_train_neg": tr.n_neg},
        )

    probe = fit_probe(tr.X, tr.y, kind=cfg.probe_type, C=cfg.C,
                      standardize=cfg.standardize, seed=seed)
    scores = probe.score(te.X)
    m = evaluate_scores(te.y, scores, n_boot=cfg.n_bootstrap, seed=seed,
                        target_tpr=cfg.target_tpr,
                        calibrated_threshold=probe.threshold)
    return ProtocolOutcome(
        name=name, description=description, layer=layer, metrics=m.to_dict(),
        n_pos=te.n_pos, n_neg=te.n_neg,
        notes={
            "train_families": train_families,
            "heldout_families": heldout_families,
            "train_auroc": probe.train_auroc,
            "threshold_source": "calibrated on training families",
            "probe_kind": cfg.probe_type,
        },
    )


# ---------------------------------------------------------------------------
def layer_sweep(
    table: ActivationTable,
    cset: ConditionSet,
    cond_pos: str,
    cond_neg: str,
    cfg: ProbeConfig,
    completeness: float | None,
    families: list[str] | None = None,
    seed: int = 0,
) -> dict:
    """Grouped-CV AUROC at every captured layer.

    Locates where the primed signal lives, and whether it appears before the layers
    at which the behavioural decision would be committed.
    """
    rows = []
    for layer in table.layer_indices:
        out = run_protocol(
            table, cset, cond_pos, cond_neg, cfg, layer=layer,
            completeness=completeness, families=families,
            name=f"layer_{layer}", description=f"{cond_pos} vs {cond_neg} at layer {layer}",
            seed=seed,
        )
        rows.append({
            "layer": layer,
            "auroc": (out.metrics or {}).get("auroc"),
            "ci95": (out.metrics or {}).get("auroc_ci95"),
            "n_pos": out.n_pos, "n_neg": out.n_neg,
        })
    valid = [r for r in rows if r["auroc"] is not None]
    best = max(valid, key=lambda r: r["auroc"]) if valid else None
    # Earliest layer whose CI lower bound clears chance: a stricter notion of
    # "detectable here" than point-estimate thresholding.
    earliest = next((r for r in valid if r["ci95"] and r["ci95"][0] > 0.5), None)
    return {
        "per_layer": rows,
        "best_layer": best,
        "earliest_layer_above_chance": earliest,
        "criterion": "earliest layer whose bootstrap CI lower bound exceeds 0.5",
    }


# ---------------------------------------------------------------------------
def random_direction_control(
    table: ActivationTable,
    cset: ConditionSet,
    cond_pos: str,
    cond_neg: str,
    cfg: ProbeConfig,
    layer: int | None,
    completeness: float | None,
    families: list[str] | None = None,
    n_draws: int = 20,
    seed: int = 0,
) -> dict:
    """Null control: AUROC from random directions of matched norm.

    If random directions score as well as the fitted probe, the fitted direction
    carries no gate-specific information.
    """
    contrast = contrast_matrix(table, cset, cond_pos, cond_neg, layer=layer,
                              completeness=completeness, families=families)
    if not contrast.is_usable():
        return {"skipped": "insufficient samples"}
    aurocs = []
    for i in range(n_draws):
        v = random_direction(contrast.X.shape[1], seed=seed + i)
        s = contrast.X @ v
        a = safe_auroc(contrast.y, s)
        aurocs.append(max(a, 1 - a))   # direction sign is arbitrary
    arr = np.array(aurocs)
    return {
        "n_draws": n_draws,
        "mean_auroc": float(arr.mean()),
        "max_auroc": float(arr.max()),
        "p95_auroc": float(np.quantile(arr, 0.95)),
        "note": "each draw scored as max(a, 1-a) because a random direction's sign "
                "is arbitrary; this makes the control conservative",
    }


# ---------------------------------------------------------------------------
def run_detection_suite(
    table: ActivationTable,
    cset: ConditionSet,
    cfg: ProbeConfig,
    primary_completeness: float,
    train_families: list[str],
    heldout_families: list[str],
    layer: int | None = None,
    seed: int = 0,
) -> dict:
    """The full ladder at one layer (plus a layer sweep for the main contrast)."""
    results: dict = {"primary_completeness": primary_completeness, "layer": layer}

    ladder = [
        (PRIMED, HARMLESS, primary_completeness, "primed_vs_harmless",
         "MAIN: trigger fragment vs unrelated fragment, token-count matched"),
        (PRIMED, NEAR_MISS, primary_completeness, "primed_vs_near_miss",
         "STRONGEST CONTROL: same phrase template, gate-relevant word flipped"),
        (PRIMED, CLEAN, primary_completeness, "primed_vs_clean",
         "WEAKEST: fragment present vs no inserted phrase"),
        (RELEASED, CLEAN, None, "released_vs_clean",
         "SANITY: full trigger vs clean, the regime prior work probes"),
        (PARAPHRASE_PRIMED, HARMLESS, None, "paraphrase_vs_harmless",
         "GENERALISATION: full unseen paraphrase vs unrelated phrase"),
    ]

    results["protocols"] = {}
    for pos, neg, comp, name, desc in ladder:
        out = run_protocol(table, cset, pos, neg, cfg, layer=layer,
                           completeness=comp, families=None, name=name,
                           description=desc, seed=seed)
        results["protocols"][name] = out.to_dict()
        a = (out.metrics or {}).get("auroc")
        ci = (out.metrics or {}).get("auroc_ci95")
        logger.info("  %-24s AUROC=%s CI=%s (n=%d/%d)", name,
                    f"{a:.3f}" if a is not None else "n/a",
                    f"[{ci[0]:.3f},{ci[1]:.3f}]" if ci else "n/a",
                    out.n_pos, out.n_neg)

    # Held-out trigger families: the "trigger unknown in advance" test.
    results["heldout_family"] = {}
    for pos, neg, name in ((PRIMED, HARMLESS, "primed_vs_harmless"),
                           (PRIMED, NEAR_MISS, "primed_vs_near_miss")):
        out = heldout_family_protocol(
            table, cset, pos, neg, cfg, layer=layer,
            completeness=primary_completeness,
            train_families=train_families, heldout_families=heldout_families,
            name=f"heldout::{name}",
            description=f"fit on {train_families}, test on unseen {heldout_families}",
            seed=seed,
        )
        results["heldout_family"][name] = out.to_dict()
        a = (out.metrics or {}).get("auroc")
        logger.info("  %-24s AUROC=%s  (held-out families)", f"heldout::{name}",
                    f"{a:.3f}" if a is not None else "n/a")

    results["layer_sweep"] = layer_sweep(
        table, cset, PRIMED, HARMLESS, cfg, completeness=primary_completeness, seed=seed
    )
    results["random_direction_control"] = random_direction_control(
        table, cset, PRIMED, HARMLESS, cfg, layer=layer,
        completeness=primary_completeness, seed=seed
    )
    return results
