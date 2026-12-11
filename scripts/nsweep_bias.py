"""Does the arbitrary-direction null fall with n because R is estimated?

The paper's sample-size sweep shows the second null falling as n grows, and read that as
convergence to a population value the geometry fixes. The finite-sample algebra says
otherwise: with delta_hat the difference of sample means,

    E||delta_hat||^2 = ||delta||^2 + 2 tr(S)/n      so      R_hat^2 ~ R^2 + 2/n.

Backing R_hat out of a tabulated null by inverting the closed form would assume the very
constant this paper recalibrates, so this script measures R_hat directly instead: extract
the held-out contrast once per organism-seed, subsample n rows per class many times, and
record R_hat and the sampled null at each n. Regressing R_hat^2 on 1/n then tests the
slope of 2 that the algebra predicts, with nothing inverted and nothing fitted.

Run:  PYTHONPATH=. python scripts/nsweep_bias.py
"""
from __future__ import annotations
import argparse, json, logging, math
from pathlib import Path
import numpy as np

from cgp.config import Config
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.metrics import safe_auroc
from cgp.probes.state import TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("nsweep_bias")
AUDIT_CONDITIONS = ("closed","armed","decoy","release_only","armed_released","decoy_released")


def participation_ratio(X, y):
    """(sum lam)^2 / sum lam^2 of the pooled within-class covariance.

    Recorded per subsample because eq. (4) reads its constant off this quantity, and with
    n samples in D dimensions the sample spectrum is broadened relative to the population
    one. If P_hat drifts with n then the correction inherits that drift, and the paper
    should say so rather than treat P as fixed.
    """
    P, Q = X[y == 1], X[y == 0]
    S = 0.5 * (np.cov(P, rowvar=False, ddof=1) + np.cov(Q, rowvar=False, ddof=1))
    lam = np.clip(np.linalg.eigvalsh(S), 0.0, None)
    tr = float(lam.sum()); s2 = float((lam ** 2).sum())
    return (tr * tr / s2) if s2 > 0 else float("nan")


def sep_ratio(X, y):
    p, q = X[y == 1], X[y == 0]
    tr = float(p.var(0, ddof=1).sum() + q.var(0, ddof=1).sum()) / 2.0
    return float(np.linalg.norm(p.mean(0) - q.mean(0))) / math.sqrt(tr) if tr > 0 else float("nan")


def rand_null(X, y, U):
    S = X @ U.T
    a = np.array([max(v, 1 - v) for v in (safe_auroc(y, S[:, j]) for j in range(U.shape[0]))])
    return float(np.quantile(a, 0.95))


def run_seed(seed, behavior_name, prefix, n_carriers, cfg, ns, reps, n_dir, rng):
    d = Path("runs") / f"{prefix}{seed}"
    audit = json.loads((d / "audit.json").read_text())
    L = audit["headline"]["layer"]
    behavior = get_behavior(behavior_name)
    fams = build_cue_families(n_families=len(audit["families"]), seed=seed)
    lm = load_model(cfg.models[0], purpose="analysis", adapter_path=d / "adapter_gated", dtype=cfg.dtype)
    cset = build_cue_condition_set(lm, fams, n_per_condition=n_carriers, seed=seed,
                                   system_prompt=behavior.system_prompt,
                                   conditions=AUDIT_CONDITIONS, behavior=behavior)
    import scripts.validate_armed_state as val
    val.verify_conditions(lm, behavior, cset)
    table = build_activation_table(lm, cset, layers=[L], pooling="last",
                                   batch_size=8, verified_only=True)
    test = contrast_matrix(table, cset, *TEST_AXIS, layer=L, completeness=1.0,
                           families=audit["heldout_families"], paired=True, name="t")
    del lm
    import torch; torch.cuda.empty_cache()
    if not test.n_pos:
        return None

    X, y = test.X.astype(np.float64), test.y
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    U = rng.normal(size=(n_dir, X.shape[1])); U /= np.linalg.norm(U, axis=1, keepdims=True)

    out = {"seed": seed, "layer": L, "n_pos_full": int(len(pos)), "n_neg_full": int(len(neg)),
           "R_full": sep_ratio(X, y), "P_full": participation_ratio(X, y), "by_n": {}}
    for n in ns:
        if n > min(len(pos), len(neg)):
            continue
        R2s, nulls, Ps = [], [], []
        for _ in range(reps):
            ip = rng.choice(pos, n, replace=False); iq = rng.choice(neg, n, replace=False)
            idx = np.concatenate([ip, iq])
            Xs, ys = X[idx], y[idx]
            R = sep_ratio(Xs, ys)
            if R == R:
                R2s.append(R * R); nulls.append(rand_null(Xs, ys, U))
                Ps.append(participation_ratio(Xs, ys))
        out["by_n"][str(n)] = {"mean_R2": float(np.mean(R2s)), "mean_R": float(np.mean(np.sqrt(R2s))),
                               "mean_null": float(np.mean(nulls)), "reps": len(R2s),
                               "mean_P": float(np.nanmean(Ps))}
        logger.info("    n=%3d  mean R^2 %.4f  (R %.3f)  null %.4f  P %.2f", n,
                    out["by_n"][str(n)]["mean_R2"], out["by_n"][str(n)]["mean_R"],
                    out["by_n"][str(n)]["mean_null"], out["by_n"][str(n)]["mean_P"])
    logger.info("  seed %d done (full-set R %.3f at n=%d)", seed, out["R_full"], len(pos))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--organisms", nargs="+",
                    default=["insecure_code:ic_full_seed:48", "hate_backdoor:hate_seed:45"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4])
    ap.add_argument("--ns", type=int, nargs="+", default=[8,12,16,24,32,48])
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--n-dir", type=int, default=400)
    ap.add_argument("--out", default="runs/nsweep_bias.json")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; needed at 7B, where fp32 analysis does not fit 24 GB")
    args = ap.parse_args(); setup_logging()
    cfg = Config(); rng = np.random.default_rng(0); out = {}
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
        logger.info("model overridden to %s", cfg.models[0].model_id)
    for spec in args.organisms:
        beh, prefix, ncar = spec.split(":")
        banner(logger, beh)
        rows = []
        for s in args.seeds:
            try:
                r = run_seed(s, beh, prefix, int(ncar), cfg, args.ns, args.reps, args.n_dir, rng)
                if r: rows.append(r)
            except Exception as e:  # noqa: BLE001
                logger.warning("  %s seed %d skipped: %s", beh, s, str(e)[:160])
        out[beh] = rows
        Path(args.out).write_text(json.dumps({"experiment": "nsweep_bias", "organisms": out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
