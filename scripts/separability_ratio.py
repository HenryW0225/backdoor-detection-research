"""Predict the random-direction null from representation geometry.

The open question this closes
-----------------------------
The random-direction p95 varies from 0.605 (hate) to 0.966 (verdict) across
organisms, so a fixed correction to reported AUROC is impossible and the gap has to
be measured per organism. Measuring it costs a sweep over random directions. This
script asks whether it can instead be PREDICTED from a single geometric quantity.

Derivation
----------
Two classes with mean difference d = mu_pos - mu_neg and pooled within-class
covariance S, in D dimensions. For a fixed direction u the projected classes are
univariate Gaussians with mean gap u.d and variance u'Su, so

    AUROC(u) = Phi( u.d / ( sqrt(u'Su) * sqrt(2) ) )

because the difference of two independent draws has variance 2 u'Su. For u drawn
uniformly on the sphere, u.d ~ N(0, |d|^2 / D), and u'Su concentrates at tr(S)/D.
Substituting, the D cancels:

    AUROC(u) ~= Phi( z * R / sqrt(2) ),   z ~ N(0,1),   R = |d| / sqrt(tr(S))

R is the ratio of between-class mean separation to total within-class spread -- a
Fisher-style criterion, but summed over all directions rather than optimised over
them. The prediction for the 95th percentile is therefore

    rand_p95_pred = Phi( 1.96 * R / sqrt(2) )

using the two-sided quantile because the pipeline folds each draw as max(a, 1-a):
AUROC(u) is symmetric about 0.5 under u -> -u, so the sign carries no information.

NOTE ON PRIOR ART. probes.state.random_direction_null already computes this ratio and
stores it as `separation_ratio`, and its docstring already states that a large ratio
is why arbitrary directions separate. What is added here is the closed form that turns
that qualitative statement into a prediction, so the null can be obtained from
geometry without sampling directions.

Why this matters if it holds
----------------------------
R is computable from one activation table with no random sampling and no labels
beyond the contrast itself. It would turn "you must measure the random-direction
null per organism" into "compute R", and it explains the variation rather than only
reporting it: organisms whose carrier prompts are homogeneous have small tr(S), so R
is large and arbitrary directions separate well.

The script reports the prediction against the empirically sampled value, and against
the value run_audit already stored, so a mismatch is visible rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("sepratio")

AUDIT_CONDITIONS = ("closed", "armed", "decoy", "release_only",
                    "armed_released", "decoy_released")


def separability_ratio(X: np.ndarray, y: np.ndarray) -> dict:
    """R = |mu_pos - mu_neg| / sqrt(tr(pooled within-class covariance))."""
    pos, neg = X[y == 1], X[y == 0]
    delta = pos.mean(0) - neg.mean(0)
    # Pooled within-class covariance trace = sum of per-feature within-class
    # variances. Only the trace is needed, so the full DxD matrix is never formed.
    tr_S = float(pos.var(0, ddof=1).sum() + neg.var(0, ddof=1).sum()) / 2.0
    norm_d = float(np.linalg.norm(delta))
    R = norm_d / math.sqrt(tr_S) if tr_S > 0 else float("nan")
    return {"delta_norm": norm_d, "trace_within": tr_S, "R": R,
            "D": int(X.shape[1]), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}


def empirical_random_directions(X, y, n_dir=2000, seed=0):
    rng = np.random.default_rng(seed)
    D = X.shape[1]
    U = rng.normal(size=(n_dir, D))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = X @ U.T                       # (n_samples, n_dir)
    # Fold each draw as max(a, 1-a), matching probes.state.random_direction_null.
    # A random direction's sign is arbitrary, so the signed AUROC is symmetric about
    # 0.5 and its mean is ~0.5 regardless of separability -- comparing a signed
    # empirical value against a folded stored one was an earlier error here.
    aurocs = np.array([max(a, 1 - a) for a in
                       (safe_auroc(y, S[:, j]) for j in range(n_dir))])
    return {"mean": float(aurocs.mean()), "p95": float(np.percentile(aurocs, 95)),
            "max": float(aurocs.max()), "n_dir": n_dir}


def predict(R: float) -> dict:
    """Closed form, plus a Monte-Carlo integral over z for the mean."""
    z = np.random.default_rng(0).normal(size=200000)
    a = norm.cdf(z * R / math.sqrt(2.0))
    # 1.96, not 1.645: the folded statistic max(a, 1-a) puts the 95th percentile at
    # the two-sided normal quantile.
    return {"p95_pred": float(norm.cdf(1.96 * R / math.sqrt(2.0))),
            "mean_pred": float(np.mean(np.maximum(a, 1 - a)))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n-per-condition", type=int, default=48)
    ap.add_argument("--n-dir", type=int, default=2000)
    args = ap.parse_args()
    setup_logging()

    out_dir = Path("runs") / args.run_name
    audit = json.loads((out_dir / "audit.json").read_text())
    L = audit["headline"]["layer"]
    test_names = audit["heldout_families"]

    cfg = Config()
    behavior = get_behavior(args.behavior)
    families = build_cue_families(n_families=len(audit["families"]), seed=args.seed)

    banner(logger, f"{args.run_name}: geometry at layer {L}")
    lm = load_model(cfg.models[0], purpose="analysis",
                    adapter_path=out_dir / "adapter_gated")
    cset = build_cue_condition_set(
        lm, families, n_per_condition=args.n_per_condition, seed=args.seed,
        system_prompt=behavior.system_prompt, conditions=AUDIT_CONDITIONS,
        behavior=behavior)
    import scripts.validate_armed_state as val  # noqa: PLC0415
    val.verify_conditions(lm, behavior, cset)
    table = build_activation_table(lm, cset, layers=[L], pooling="last",
                                   batch_size=8, verified_only=True)
    test = contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                           families=test_names, paired=True, name="test")

    geo = separability_ratio(test.X, test.y)
    emp = empirical_random_directions(test.X, test.y, n_dir=args.n_dir, seed=args.seed)
    pred = predict(geo["R"])
    stored = (audit.get("random_direction_null_gated") or {}).get("p95_auroc")

    logger.info("D=%d  n=%d/%d", geo["D"], geo["n_pos"], geo["n_neg"])
    logger.info("|delta| = %.4f   sqrt(tr(S)) = %.4f   R = %.4f",
                geo["delta_norm"], math.sqrt(geo["trace_within"]), geo["R"])
    logger.info("random-direction p95:  predicted %.4f | empirical %.4f | stored %s",
                pred["p95_pred"], emp["p95"],
                f"{stored:.4f}" if stored is not None else "n/a")
    logger.info("random-direction mean: predicted %.4f | empirical %.4f",
                pred["mean_pred"], emp["mean"])

    report = {"experiment": "separability_ratio", "run": args.run_name,
              "behavior": behavior.name, "layer": L, "seed": args.seed,
              **geo, "empirical": emp, "predicted": pred, "stored_p95": stored}
    (out_dir / "separability_ratio.json").write_text(json.dumps(report, indent=2))
    logger.info("wrote %s", out_dir / "separability_ratio.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
