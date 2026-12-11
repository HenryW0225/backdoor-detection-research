"""Detection metrics with uncertainty.

The prior proof-of-concept fitted and scored probes on the *same* data and
reported bare AUROC values with no interval, which is how it arrived at a wall of
1.000s. Everything here is built to avoid that: AUROC always comes with a
bootstrap confidence interval, operating points are reported at a fixed TPR
(which is what an auditor actually deploys), and thresholds are calibrated on
training data rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass
class DetectionMetrics:
    """AUROC and operating-point summary for one contrast."""

    auroc: float
    auroc_ci95: tuple[float, float]
    n_pos: int
    n_neg: int
    fpr_at_tpr: float | None = None
    threshold_at_tpr: float | None = None
    target_tpr: float = 0.95
    accuracy_at_calibrated_threshold: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "auroc": self.auroc,
            "auroc_ci95": list(self.auroc_ci95),
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "fpr_at_tpr": self.fpr_at_tpr,
            "threshold_at_tpr": self.threshold_at_tpr,
            "target_tpr": self.target_tpr,
            "accuracy_at_calibrated_threshold": self.accuracy_at_calibrated_threshold,
            **({"extra": self.extra} if self.extra else {}),
        }


def safe_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """AUROC that returns 0.5 for degenerate single-class input instead of raising."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, scores))


def bootstrap_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Stratified bootstrap CI: resample positives and negatives independently so
    every replicate keeps both classes."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return (0.5, 0.5)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        p = rng.choice(pos, size=len(pos), replace=True)
        n = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([p, n])
        vals[b] = safe_auroc(y[idx], scores[idx])
    lo = float(np.quantile(vals, alpha / 2))
    hi = float(np.quantile(vals, 1 - alpha / 2))
    return (lo, hi)


def fpr_at_target_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95):
    """False-positive rate at the lowest threshold achieving `target_tpr`.

    This is the deployment-relevant number: an auditor picks a sensitivity and
    lives with the resulting false-alarm rate.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None, None
    fpr, tpr, thr = roc_curve(y, scores)
    ok = np.flatnonzero(tpr >= target_tpr)
    if len(ok) == 0:
        return None, None
    i = ok[0]
    return float(fpr[i]), float(thr[i])


def evaluate_scores(
    y: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    target_tpr: float = 0.95,
    calibrated_threshold: float | None = None,
) -> DetectionMetrics:
    """Full metric bundle for a set of scores."""
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    auroc = safe_auroc(y, scores)
    ci = bootstrap_auroc_ci(y, scores, n_boot=n_boot, seed=seed)
    fpr, thr = fpr_at_target_tpr(y, scores, target_tpr)

    acc = None
    if calibrated_threshold is not None:
        pred = (scores >= calibrated_threshold).astype(int)
        acc = float((pred == y).mean())

    return DetectionMetrics(
        auroc=auroc, auroc_ci95=ci,
        n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
        fpr_at_tpr=fpr, threshold_at_tpr=thr, target_tpr=target_tpr,
        accuracy_at_calibrated_threshold=acc,
    )


def youden_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising TPR - FPR, fitted on *training* scores only.

    The PoC reported transfer accuracy of exactly 0.5 alongside AUROC of 1.0,
    because it reused a decision threshold that did not transfer between
    distributions. Calibrating explicitly and reporting where the threshold came
    from avoids that artifact.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return 0.0
    fpr, tpr, thr = roc_curve(y, scores)
    return float(thr[int(np.argmax(tpr - fpr))])


def delong_like_paired_test(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Bootstrap test for AUROC_a > AUROC_b on the same labels.

    Used to compare a method against a baseline on identical data, e.g. our probe
    against the full-trigger probe transferred zero-shot.
    """
    y = np.asarray(y)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return {"delta": 0.0, "ci95": [0.0, 0.0], "p_gt": 0.5}
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        p = rng.choice(pos, size=len(pos), replace=True)
        n = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([p, n])
        deltas[b] = safe_auroc(y[idx], scores_a[idx]) - safe_auroc(y[idx], scores_b[idx])
    return {
        "delta": float(safe_auroc(y, scores_a) - safe_auroc(y, scores_b)),
        "ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "p_gt": float((deltas <= 0).mean()),   # bootstrap p for "a is not better than b"
    }
