"""Grouped cross-validation on the fit contrast, the only input to layer choice.

Folds are split by carrier task, so no carrier appears on both sides of a split, and the
out-of-fold scores are pooled into one AUROC.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

from ..config import ProbeConfig
from .extract import Contrast
from .linear import LinearProbe, fit_probe
from .metrics import safe_auroc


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
