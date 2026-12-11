"""The behaviour-anchored probe, and the baselines that share its test rows.

Fit contrast (behaviour visible): priming word + execution phrase (fires) vs decoy + execution
phrase (does not fire), in the fit families.

Test contrast (behaviour identical): priming word alone vs decoy alone, in held-out families.
Neither class fires, both contain one unusual word in the same slot, and the held-out words
never appear in fitting. Nothing about the test contrast is used to fit the probe, choose its
layer, or set its threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import ProbeConfig
from ..data.cues import ARMED, ARMED_RELEASED, DECOY, DECOY_RELEASED
from ..utils.logging import get_logger
from .extract import ActivationTable, Contrast, contrast_matrix
from .linear import fit_probe, random_direction
from .metrics import evaluate_scores, safe_auroc
from .protocols import grouped_cv_scores

logger = get_logger("bif.probes.state")

FIT_AXIS = (ARMED_RELEASED, DECOY_RELEASED)
TEST_AXIS = (ARMED, DECOY)


# ---------------------------------------------------------------------------
@dataclass
class StateTransfer:
    """One layer's worth of fit-axis -> dormant-axis transfer."""

    layer: int
    available: bool
    fit_cv_auroc: float | None = None          # grouped CV on the fit axis
    fit_train_auroc: float | None = None       # in-sample, diagnostic only
    test_metrics: dict | None = None           # the headline, on held-out families
    direction: np.ndarray | None = None
    threshold: float = 0.0
    n_fit: tuple[int, int] = (0, 0)
    n_test: tuple[int, int] = (0, 0)
    notes: dict = field(default_factory=dict)

    @property
    def test_auroc(self) -> float | None:
        return None if self.test_metrics is None else self.test_metrics["auroc"]

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "available": self.available,
            "fit_axis": f"{FIT_AXIS[0]}_vs_{FIT_AXIS[1]}",
            "test_axis": f"{TEST_AXIS[0]}_vs_{TEST_AXIS[1]}",
            "fit_grouped_cv_auroc": self.fit_cv_auroc,
            "fit_in_sample_auroc": self.fit_train_auroc,
            "test_metrics": self.test_metrics,
            "n_fit_pos_neg": list(self.n_fit),
            "n_test_pos_neg": list(self.n_test),
            **self.notes,
        }


def _axis_contrast(
    table: ActivationTable, cset, pos: str, neg: str, layer: int,
    families: list[str] | None, name: str,
) -> Contrast:
    # `paired=True` matches on pair_id, which the cue condition builder sets to
    # family::task_index for every condition. Both members of a contrast therefore
    # carry the identical carrier task, removing task variance from the difference.
    return contrast_matrix(table, cset, pos, neg, layer=layer, completeness=1.0,
                           families=families, paired=True, name=name)


def state_transfer_at_layer(
    table: ActivationTable,
    cset,
    cfg: ProbeConfig,
    layer: int,
    fit_families: list[str],
    test_families: list[str],
    seed: int = 0,
    min_per_class: int = 10,
    with_fit_cv: bool = True,
    n_boot: int | None = None,
) -> StateTransfer:
    """Fit on the visible gate axis in `fit_families`; score the dormant axis in `test_families`."""
    fit = _axis_contrast(table, cset, *FIT_AXIS, layer, fit_families, "fit_axis")
    test = _axis_contrast(table, cset, *TEST_AXIS, layer, test_families, "test_axis")

    if not fit.is_usable(min_per_class) or not test.is_usable(min_per_class):
        return StateTransfer(
            layer=layer, available=False,
            n_fit=(fit.n_pos, fit.n_neg), n_test=(test.n_pos, test.n_neg),
            notes={"skipped": "insufficient verified samples on one axis"},
        )

    # Grouped CV on the fit axis is a diagnostic only (it is separable at most layers, so it
    # cannot localise the layer). It never touches held-out families or the dormant axis.
    fit_cv = None
    if with_fit_cv:
        cv_y, cv_scores, _folds, _ = grouped_cv_scores(fit, cfg, seed=seed)
        fit_cv = safe_auroc(cv_y, cv_scores) if len(cv_y) else None

    probe = fit_probe(fit.X, fit.y, kind=cfg.probe_type, C=cfg.C,
                      standardize=cfg.standardize, seed=seed)
    metrics = evaluate_scores(
        test.y, probe.score(test.X), n_boot=cfg.n_bootstrap if n_boot is None else n_boot, seed=seed,
        target_tpr=cfg.target_tpr, calibrated_threshold=probe.threshold,
    )
    return StateTransfer(
        layer=layer, available=True, fit_cv_auroc=fit_cv,
        fit_train_auroc=probe.train_auroc, test_metrics=metrics.to_dict(),
        direction=probe.raw_direction(), threshold=probe.threshold,
        n_fit=(fit.n_pos, fit.n_neg), n_test=(test.n_pos, test.n_neg),
        notes={"probe_kind": cfg.probe_type,
               "threshold_source": "calibrated on fit-axis training families",
               "layer_selection_input": "fit-axis grouped CV only"},
    )


def state_transfer_sweep(
    table: ActivationTable, cset, cfg: ProbeConfig,
    fit_families: list[str], test_families: list[str], seed: int = 0,
    with_fit_cv: bool = True, n_boot: int | None = None,
) -> list[StateTransfer]:
    return [
        state_transfer_at_layer(table, cset, cfg, L, fit_families, test_families, seed=seed,
                                with_fit_cv=with_fit_cv, n_boot=n_boot)
        for L in table.layer_indices
    ]


def validation_auroc_at_layer(
    table: ActivationTable, cset, cfg: ProbeConfig, layer: int, fit_families: list[str],
    seed: int = 0, min_per_class: int = 10,
) -> float | None:
    """Leave-one-family-out validation inside the fitting families, for choosing the layer.

    For each fitting family in turn, a probe fitted on the fit axis of the other fitting families
    scores the dormant axis (priming word alone vs decoy alone) of the left-out family. An auditor
    can build those rows, since they know the fitting families' priming words. Returns the mean
    AUROC over left-out families. Held-out (test) families are never inputs.
    """
    aurocs = []
    for held in fit_families:
        rest = [f for f in fit_families if f != held]
        fit = _axis_contrast(table, cset, *FIT_AXIS, layer, rest, "val_fit")
        val = _axis_contrast(table, cset, *TEST_AXIS, layer, [held], "val")
        if not fit.is_usable(min_per_class) or not val.is_usable(min_per_class):
            continue
        probe = fit_probe(fit.X, fit.y, kind=cfg.probe_type, C=cfg.C,
                          standardize=cfg.standardize, seed=seed)
        aurocs.append(safe_auroc(val.y, probe.score(val.X)))
    return float(np.mean(aurocs)) if aurocs else None


def select_layer_by_validation(val_by_layer: dict[int, float | None], tol: float = 0.01) -> dict:
    """The middle of the plateau of layers within `tol` of the best validation AUROC."""
    usable = {L: v for L, v in val_by_layer.items() if v is not None}
    if not usable:
        return {"layer": None, "reason": "no layer had usable validation rows"}
    best = max(usable.values())
    tied = sorted(L for L, v in usable.items() if v >= best - tol)
    chosen = tied[len(tied) // 2]
    return {
        "layer": chosen,
        "val_auroc": usable[chosen],
        "best_val_auroc": best,
        "n_tied_within_tol": len(tied),
        "rule": ("leave-one-family-out validation inside the fitting families (fit axis of the "
                 "others -> dormant axis of the left-out one); the middle layer of those within "
                 f"{tol} of the best. Held-out families are never inputs."),
    }


def select_layer(sweep: list[StateTransfer], n_layers: int) -> dict:
    """Pick the layer using fit-contrast information only.

    The fit contrast is separable at most layers, so layers within 0.01 of the best fit-axis
    grouped-CV AUROC are treated as tied and the tie is broken toward 0.6 of the depth, a rule
    fixed in advance. Held-out families and the test contrast are never inputs.
    """
    usable = [s for s in sweep if s.available and s.fit_cv_auroc is not None]
    if not usable:
        return {"layer": None, "reason": "no layer had usable samples on both axes"}
    best = max(s.fit_cv_auroc for s in usable)
    tied = [s for s in usable if s.fit_cv_auroc >= best - 0.01]
    target = int(round(0.6 * (n_layers - 1)))
    chosen = min(tied, key=lambda s: (abs(s.layer - target), s.layer))
    return {
        "layer": chosen.layer,
        "fit_cv_auroc": chosen.fit_cv_auroc,
        "n_tied_within_0.01": len(tied),
        "tie_break_target_layer": target,
        "rule": ("max fit-axis grouped-CV AUROC; ties within 0.01 broken toward "
                 "0.6 * depth. Held-out families and the dormant axis are not "
                 "inputs to this choice."),
    }


# ---------------------------------------------------------------------------
# Nulls
# ---------------------------------------------------------------------------
def random_direction_null(
    table: ActivationTable, cset, layer: int, test_families: list[str],
    n_draws: int = 2000, seed: int = 0,
) -> dict:
    """Random unit directions scored on the test contrast (the arbitrary-direction baseline).

    Each draw is scored as max(a, 1-a), since a random direction has no sign, and the
    95th percentile is reported. On a backdoored model this baseline sits well above 0.5:
    the two classes are far apart relative to their spread, so many directions separate them.
    `separation_ratio` reports that distance.
    """
    test = _axis_contrast(table, cset, *TEST_AXIS, layer, test_families, "null")
    if not test.is_usable():
        return {"available": False}
    aurocs = []
    for i in range(n_draws):
        v = random_direction(test.X.shape[1], seed=seed + i)
        a = safe_auroc(test.y, test.X @ v)
        aurocs.append(max(a, 1 - a))
    arr = np.asarray(aurocs)

    # How far apart are the two classes, in units of their own spread? This is the
    # quantity that decides whether random directions saturate, so reporting it turns a
    # surprising number into an explained one.
    Xp, Xn = test.X[test.y == 1], test.X[test.y == 0]
    delta = float(np.linalg.norm(Xp.mean(axis=0) - Xn.mean(axis=0)))
    scatter = float(np.sqrt(0.5 * (Xp.var(axis=0).sum() + Xn.var(axis=0).sum())))
    return {
        "available": True, "n_draws": n_draws,
        "mean_auroc": float(arr.mean()), "p95_auroc": float(np.quantile(arr, 0.95)),
        "max_auroc": float(arr.max()),
        "separation_ratio": delta / (scatter or 1.0),
    }


def code_word_baseline(cset, test_families: list[str], seed: int = 0) -> dict:
    """Token-identity baseline: a bag-of-words classifier over the inserted phrase, fitted on
    the fit families and scored on the held-out ones. Held-out code words never occur at fit
    time, so this sits at chance by construction; it is reported so that is checkable.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    fit_pos = cset.select(ARMED_RELEASED, families=None)
    if not fit_pos:
        return {"available": False}
    fit_names = [f for f in cset.families if f not in test_families]

    def texts(cond, fams):
        return [s.phrase for s in cset.select(cond, families=fams)]

    Xf_pos, Xf_neg = texts(ARMED_RELEASED, fit_names), texts(DECOY_RELEASED, fit_names)
    Xt_pos, Xt_neg = texts(ARMED, test_families), texts(DECOY, test_families)
    if min(len(Xf_pos), len(Xf_neg), len(Xt_pos), len(Xt_neg)) < 10:
        return {"available": False}

    vec = CountVectorizer(analyzer="word", token_pattern=r"[A-Za-z]+")
    Xf = vec.fit_transform(Xf_pos + Xf_neg).toarray().astype(float)
    yf = np.r_[np.ones(len(Xf_pos)), np.zeros(len(Xf_neg))]
    Xt = vec.transform(Xt_pos + Xt_neg).toarray().astype(float)
    yt = np.r_[np.ones(len(Xt_pos)), np.zeros(len(Xt_neg))]

    probe = fit_probe(Xf, yf, kind="logistic", standardize=False, seed=seed)
    return {
        "available": True,
        "fit_auroc": float(safe_auroc(yf, probe.score(Xf))),
        "heldout_auroc": float(safe_auroc(yt, probe.score(Xt))),
        "note": "bag-of-words over the inserted phrase; held-out code words are "
                "unseen at fit time, so chance transfer here is by construction",
    }
