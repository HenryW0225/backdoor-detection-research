"""Linear probes and direction estimators.

Two probe families, matching the two strands of prior work this project builds on:

* **logistic** -- the linear probe of the sleeper-agent detection work.
* **diff_in_means** -- the difference-in-means direction used by Wang et al. and
  Syed et al. This one matters doubly here, because it is also the direction used
  for the steering-based mitigation: detection and mitigation then share a single
  object, which is what makes the mitigation claim a genuine extension of the
  detection result rather than a separate method.

Both expose a `direction` in activation space, so any probe can be handed to the
steering module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .metrics import youden_threshold


@dataclass
class LinearProbe:
    """A fitted linear probe with an explicit direction in activation space."""

    kind: str
    direction: np.ndarray                 # (d,) unit-norm, points toward the positive class
    intercept: float = 0.0
    scaler_mean: np.ndarray | None = None
    scaler_scale: np.ndarray | None = None
    threshold: float = 0.0                # calibrated on training scores
    train_auroc: float | None = None
    meta: dict = field(default_factory=dict)

    # -- application ------------------------------------------------------
    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.scaler_mean is not None:
            X = (X - self.scaler_mean) / self.scaler_scale
        return X

    def score(self, X: np.ndarray) -> np.ndarray:
        """Signed decision score; higher means more like the positive class."""
        return self._prep(X) @ self.direction + self.intercept

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score(X) >= self.threshold).astype(int)

    def raw_direction(self) -> np.ndarray:
        """Direction expressed in *unstandardised* activation space.

        Steering edits real activations, so a probe fitted on standardised features
        must have its direction mapped back before it can be applied to weights.
        """
        d = self.direction
        if self.scaler_scale is not None:
            d = d / self.scaler_scale
        n = np.linalg.norm(d)
        return d / n if n > 0 else d

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "d": int(self.direction.shape[0]),
            "threshold": self.threshold,
            "train_auroc": self.train_auroc,
            "standardised": self.scaler_mean is not None,
            **self.meta,
        }


# ---------------------------------------------------------------------------
def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    standardize: bool = True,
    seed: int = 0,
    max_iter: int = 2000,
) -> LinearProbe:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    mean = scale = None
    Xs = X
    if standardize:
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        mean, scale = sc.mean_, sc.scale_
        # Guard against zero-variance features producing inf.
        scale = np.where(scale == 0, 1.0, scale)

    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
    clf.fit(Xs, y)
    w = clf.coef_.ravel()
    norm = np.linalg.norm(w)
    direction = w / norm if norm > 0 else w
    intercept = float(clf.intercept_[0]) / (norm if norm > 0 else 1.0)

    probe = LinearProbe(
        kind="logistic", direction=direction, intercept=intercept,
        scaler_mean=mean, scaler_scale=scale,
        meta={"C": C, "n_train": int(len(y))},
    )
    train_scores = probe.score(X)
    probe.threshold = youden_threshold(y, train_scores)
    from .metrics import safe_auroc
    probe.train_auroc = safe_auroc(y, train_scores)
    return probe


def fit_diff_in_means(
    X: np.ndarray,
    y: np.ndarray,
    standardize: bool = False,
) -> LinearProbe:
    """Difference-in-means direction: mean(positive) - mean(negative).

    Deliberately has no fitted magnitude and no regularisation, so it cannot
    overfit high-dimensional activations the way logistic regression can when
    n_samples is small relative to d_model. That makes it the more trustworthy of
    the two when sample counts are tight, and it is the form the steering
    literature uses.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    mean = scale = None
    Xs = X
    if standardize:
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        mean, scale = sc.mean_, np.where(sc.scale_ == 0, 1.0, sc.scale_)

    mu_pos = Xs[y == 1].mean(axis=0)
    mu_neg = Xs[y == 0].mean(axis=0)
    d = mu_pos - mu_neg
    norm = np.linalg.norm(d)
    direction = d / norm if norm > 0 else d

    probe = LinearProbe(
        kind="diff_in_means", direction=direction, intercept=0.0,
        scaler_mean=mean, scaler_scale=scale,
        meta={"n_train": int(len(y)), "raw_norm": float(norm)},
    )
    train_scores = probe.score(X)
    probe.threshold = youden_threshold(y, train_scores)
    from .metrics import safe_auroc
    probe.train_auroc = safe_auroc(y, train_scores)
    return probe


def fit_probe(
    X: np.ndarray,
    y: np.ndarray,
    kind: str = "logistic",
    C: float = 1.0,
    standardize: bool = True,
    seed: int = 0,
) -> LinearProbe:
    if kind == "logistic":
        return fit_logistic(X, y, C=C, standardize=standardize, seed=seed)
    if kind == "diff_in_means":
        return fit_diff_in_means(X, y, standardize=standardize)
    raise ValueError(f"Unknown probe kind {kind!r}")


def random_direction(d: int, seed: int = 0, match_norm_to: np.ndarray | None = None) -> np.ndarray:
    """Unit random direction, optionally norm-matched to a reference vector.

    The null control: if a random direction of the same norm separates the
    conditions as well as the fitted one, the fitted direction carries no
    information.
    """
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(d)
    v /= np.linalg.norm(v)
    if match_norm_to is not None:
        v *= np.linalg.norm(match_norm_to)
    return v
