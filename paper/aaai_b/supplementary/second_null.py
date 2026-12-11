"""Both nulls for a linear probe, and the closed-form prediction of the second one.

    import numpy as np
    from second_null import report
    print(report(X, y, scores))      # X: (n, D) held-out activations, y: 0/1 labels, scores: probe

Definitions follow the paper.
  chance        95th percentile of the permutation null, 0.5 + 1.645 sqrt((n1 + n2 + 1) / (12 n1 n2))
  second null   95th percentile of max(a, 1 - a) over random unit directions u, where a is the AUROC
                of X @ u against the true labels y
  margin        probe AUROC minus the second null
  prediction    Phi(k R / sqrt 2), k = 1.96 sqrt(1 + 2 / P), with R = |mu1 - mu0| / sqrt(tr S) and
                P = (tr S)^2 / tr(S^2), where S is the pooled within-class covariance (the mean of
                the two class covariances). R and P need only X and y, so the prediction is available
                before any probe is fitted.

The paper computes all of these on raw residual-stream activations at the probe's layer. Running this
file checks the prediction against the measurement on synthetic anisotropic data.
"""
from __future__ import annotations

import math

import numpy as np


def auroc(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Rank AUROC of scores s (n,) or (n, k) against binary labels y, with ties counted as half."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    if s.ndim == 1:
        s = s[:, None]
    n1, n0 = int(y.sum()), int((~y).sum())
    order = np.argsort(s, axis=0, kind="mergesort")
    ranks = np.empty_like(s)
    for j in range(s.shape[1]):     # average ranks for ties
        col, idx = s[:, j], order[:, j]
        sv = col[idx]
        r = np.arange(1, len(col) + 1, dtype=float)
        start = 0
        while start < len(sv):
            end = start
            while end + 1 < len(sv) and sv[end + 1] == sv[start]:
                end += 1
            r[start:end + 1] = 0.5 * (start + end) + 1
            start = end + 1
        ranks[idx, j] = r
    a = (ranks[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return a if a.size > 1 else a[0]


def chance(n1: int, n0: int) -> float:
    """95th percentile of the permutation null (normal approximation to Mann-Whitney U)."""
    return 0.5 + 1.645 * math.sqrt((n1 + n0 + 1) / (12 * n1 * n0))


def second_null(X: np.ndarray, y: np.ndarray, n_dir: int = 2000, seed: int = 0, q: float = 0.95) -> float:
    """q-quantile of max(a, 1 - a) over n_dir random unit directions. Costs one matrix product."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((X.shape[1], n_dir))
    U /= np.linalg.norm(U, axis=0, keepdims=True)
    a = auroc(y, X @ U)
    return float(np.quantile(np.maximum(a, 1 - a), q))


def geometry(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """R and P of the paper, without forming the D x D covariance (works for large D)."""
    y = np.asarray(y).astype(bool)
    P1, P0 = X[y], X[~y]
    d = P1.mean(0) - P0.mean(0)
    # S = A^T A with A stacking the centred classes, so tr S = |A|_F^2 and tr S^2 = |A A^T|_F^2
    A = np.vstack([(P1 - P1.mean(0)) / math.sqrt(2 * (len(P1) - 1)),
                   (P0 - P0.mean(0)) / math.sqrt(2 * (len(P0) - 1))])
    G = A @ A.T
    trS = float(np.trace(G))
    trS2 = float((G * G).sum())
    return float(np.linalg.norm(d) / math.sqrt(trS)), trS ** 2 / trS2


def predict(X: np.ndarray, y: np.ndarray) -> float:
    """The paper's Eq. 1: the second null predicted from R and P alone."""
    R, P = geometry(X, y)
    k = 1.96 * math.sqrt(1 + 2 / P)
    return 0.5 * (1 + math.erf(k * R / math.sqrt(2) / math.sqrt(2)))


def report(X: np.ndarray, y: np.ndarray, scores: np.ndarray | None = None, n_dir: int = 2000) -> dict:
    y = np.asarray(y).astype(int)
    R, P = geometry(X, y)
    out = {"chance": chance(int(y.sum()), int((1 - y).sum())), "second_null": second_null(X, y, n_dir),
           "predicted_second_null": predict(X, y), "R": R, "P": P}
    if scores is not None:
        out["probe_auroc"] = float(auroc(y, scores))
        out["margin"] = out["probe_auroc"] - out["second_null"]
    return out


if __name__ == "__main__":
    # synthetic check: anisotropic classes 0.6 apart along the high-variance directions
    rng = np.random.default_rng(0)
    D, n = 1024, 96
    scale = np.sqrt(np.exp(-np.arange(D) / 12.0))
    X = rng.standard_normal((2 * n, D)) * scale
    y = np.r_[np.ones(n), np.zeros(n)]
    X[y == 1, :8] += 0.35 * scale[:8]
    w = X[y == 1].mean(0) - X[y == 0].mean(0)      # a difference-of-means probe, for illustration
    r = report(X, y, X @ w)
    for k_, v in r.items():
        print(f"{k_:22s} {v:.3f}")
    assert abs(r["predicted_second_null"] - r["second_null"]) < 0.05, "prediction should track the measurement"
    print("ok: the prediction tracks the measured second null")
