"""Why the closed form under-predicts the arbitrary-direction null.

The paper's closed form assumes that for u uniform on the sphere the projected
separation d(u) is exactly N(0, R^2), giving p95 = Phi(1.96 R / sqrt 2). Measured
against 126 (R, null) pairs that law under-predicts the null 126/126 times, mean
+0.044. A single refitted constant k = 2.48 cuts the error 4x and is stable in R,
so the functional form is right and the Gaussian constant is wrong.

Two things can inflate the constant, and they are separable:

  1. spread   -- d(u) = (dmu.u)/sqrt(u'Su). The step from u'Su to tr(S)/p assumes
                 S isotropic. For anisotropic S the denominator fluctuates, and a
                 fluctuating denominator inflates the spread of the ratio. To first
                 order the relative variance of u'Su is 2/PR, where the
                 participation ratio PR = (sum lambda)^2 / sum lambda^2 is the
                 effective dimension of the spectrum. So the inflation should be a
                 computable function of PR, not a free constant.

  2. tails    -- the same fluctuating denominator makes d(u) heavier-tailed than
                 normal, which pushes the 95th percentile out further than 1.96 sd.

This script measures both, and separates geometry from data non-normality with a
synthetic control: Gaussian samples with the SAME eigenspectrum and the same dmu.
If the control reproduces the measured k, the inflation is pure geometry and is
predictable from S alone -- no calibration needed. If it does not, the residue is
non-normality of the activations themselves.

Run:  PYTHONPATH=. python scripts/anisotropy.py
"""
from __future__ import annotations
import argparse, json, logging, math
from pathlib import Path
import numpy as np
from scipy import stats

from cgp.config import Config, ProbeConfig
from cgp.data.behaviors import get_behavior
from cgp.data.cues import build_cue_condition_set, build_cue_families
from cgp.models.loader import load_model
from cgp.probes.extract import build_activation_table, contrast_matrix
from cgp.probes.state import FIT_AXIS, TEST_AXIS
from cgp.utils.logging import banner, setup_logging

logger = logging.getLogger("anisotropy")


def Phi(x):
    from scipy.special import ndtr
    return ndtr(x)

AUDIT_CONDITIONS = ("closed","armed","decoy","release_only","armed_released","decoy_released")
SQ2 = math.sqrt(2.0)


def dprime_many(X, y, U):
    """d(u) for every row of U at once. Matches scripts/zscore.dprime."""
    P, Q = X[y == 1] @ U.T, X[y == 0] @ U.T          # (n_pos,k), (n_neg,k)
    sd = np.sqrt(0.5 * (P.var(0, ddof=1) + Q.var(0, ddof=1)))
    out = np.full(U.shape[0], np.nan)
    ok = sd > 0
    out[ok] = (P.mean(0)[ok] - Q.mean(0)[ok]) / sd[ok]
    return out


def auroc_many(X, y, U):
    """Empirical (rank) AUROC along every direction in U, vectorised.

    This is the statistic the audit actually reports. The closed form reaches it from R by
    two separate Gaussian steps, and they fail independently:

      step 1   d(u) ~ N(0, R^2) over random u          -- a claim about the GEOMETRY
      step 2   AUROC(u) = Phi(d(u)/sqrt2) for each u   -- a claim about the PROJECTED DATA

    Step 1 depends only on (lam, a) and the ablation above tests it. Step 2 needs each
    projection to be Gaussian within class, which real activations need not be. Measuring
    both against the same directions says which one carries the bias.
    """
    P, Q = X[y == 1] @ U.T, X[y == 0] @ U.T          # (n_pos,k), (n_neg,k)
    npos, nneg = P.shape[0], Q.shape[0]
    allv = np.vstack([P, Q])                          # (n,k)
    order = np.argsort(allv, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    idx = np.arange(allv.shape[0])[:, None]
    np.put_along_axis(ranks, order, np.broadcast_to(idx, order.shape).astype(np.float64), axis=0)
    # average ranks over ties so the AUROC matches the usual definition
    srt = np.take_along_axis(allv, order, axis=0)
    for j in range(allv.shape[1]):
        col = srt[:, j]
        i = 0
        while i < len(col):
            k = i
            while k + 1 < len(col) and col[k + 1] == col[i]:
                k += 1
            if k > i:
                ranks[order[i:k + 1, j], j] = 0.5 * (i + k)
            i = k + 1
    rpos = ranks[:npos, :].sum(0)
    return (rpos - npos * (npos - 1) / 2.0) / (npos * nneg)


def geometry(X, y):
    """Pooled within-class covariance, its spectrum, dmu and R -- as the paper defines them."""
    P, Q = X[y == 1], X[y == 0]
    S = 0.5 * (np.cov(P, rowvar=False, ddof=1) + np.cov(Q, rowvar=False, ddof=1))
    dmu = P.mean(0) - Q.mean(0)
    lam, V = np.linalg.eigh(S)
    lam = np.clip(lam, 0.0, None)
    tr = float(lam.sum())
    R = float(np.linalg.norm(dmu)) / math.sqrt(tr) if tr > 0 else float("nan")
    PR = (tr ** 2) / float((lam ** 2).sum()) if (lam ** 2).sum() > 0 else float("nan")
    return S, lam, V, dmu, R, PR


def d_exact(a, lam, W):
    """d(u) for directions W, computed from the spectrum alone.

    d(u) = (delta.u) / sqrt(u'Su) exactly -- the numerator is the mean gap and the
    denominator is the pooled projected SD, which is what dprime computes. Writing u in
    the eigenbasis of S (still uniform, since the basis is orthonormal) leaves
    d = (a.w) / sqrt(sum_i lam_i w_i^2). So the distribution of d over random directions
    is a function of (lam, a) and nothing else: not of the sample size, and not of whether
    the activations are Gaussian. That is why the control below is an ablation on (lam, a)
    rather than a resampling of synthetic data -- resampling would answer a question about
    sampling noise that does not arise here, and would apply the sampling distortion twice.
    """
    den = np.sqrt(W ** 2 @ lam)
    out = np.full(W.shape[0], np.nan)
    ok = den > 0
    out[ok] = (W @ a)[ok] / den[ok]
    return out


def summarise(d, R):
    d = d[np.isfinite(d)]
    p95 = float(np.quantile(np.abs(d), 0.95))
    return {"k": p95 / R if R > 0 else float("nan"),
            "sd_over_R": float(d.std(ddof=1)) / R if R > 0 else float("nan"),
            "kurtosis": float(stats.kurtosis(d)),
            "p95_abs_d": p95}


def ablate(lam, a, W):
    """Which feature of the geometry pushes k above the Gaussian 1.96?

    real     -- the measured spectrum and the measured alignment of delta with it.
    randdir  -- same spectrum, delta rotated to a random direction of the same norm.
                Isolates ALIGNMENT: how much of the inflation is delta sitting on the
                high-variance eigendirections rather than spread over the spectrum.
    flat     -- same |delta|, isotropic spectrum of the same trace. Must return ~1.96;
                it is the check that the machinery agrees with the closed form.
    """
    rng = np.random.default_rng(12345)
    tr = float(lam.sum())
    R_of = lambda aa, ll: float(np.linalg.norm(aa)) / math.sqrt(float(ll.sum()))
    out = {}
    out["real"] = summarise(d_exact(a, lam, W), R_of(a, lam))

    b = rng.normal(size=a.shape); b *= np.linalg.norm(a) / (np.linalg.norm(b) or 1.0)
    out["randdir"] = summarise(d_exact(b, lam, W), R_of(b, lam))

    flat = np.full_like(lam, tr / len(lam))
    out["flat"] = summarise(d_exact(a, flat, W), R_of(a, flat))
    return out


def run_seed(seed, behavior_name, prefix, n_carriers, n_dir, cfg, rng):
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
    S, lam, V, dmu, R, PR = geometry(X, y)
    p = X.shape[1]
    U = rng.normal(size=(n_dir, p)); U /= np.linalg.norm(U, axis=1, keepdims=True)

    a = V.T @ dmu
    W = rng.normal(size=(n_dir, p)); W /= np.linalg.norm(W, axis=1, keepdims=True)
    abl = ablate(lam, a, W)
    # cross-check: the ablation math must agree with the direct measurement on X
    d_dir = dprime_many(X, y, U)
    direct = summarise(d_dir, R)

    # the two-step decomposition, all on the SAME directions U
    a_emp = auroc_many(X, y, U)                      # what the audit measures
    a_emp_f = np.maximum(a_emp, 1.0 - a_emp)         # folded, as the null is reported
    a_gauss_f = np.maximum.reduce([Phi(d_dir / SQ2), 1.0 - Phi(d_dir / SQ2)])
    steps = {
        "p95_empirical": float(np.nanquantile(a_emp_f, 0.95)),
        "p95_gauss_from_d": float(np.nanquantile(a_gauss_f, 0.95)),
        "p95_closed_form": float(Phi(1.96 * R / SQ2)),
    }
    steps["err_step2_data"] = steps["p95_empirical"] - steps["p95_gauss_from_d"]
    steps["err_step1_geom"] = steps["p95_gauss_from_d"] - steps["p95_closed_form"]

    # first-order theory: relative sd of u'Su is sqrt(2/PR); propagating it through the
    # square root in the denominator scales the spread of d by ~ (1 + 1/(2 PR))^(1/2)... the
    # honest move is to report the measured inflation next to PR and let the synthetic
    # control say whether PR alone accounts for it.
    a2 = a ** 2; a2 = a2 / (a2.sum() or 1.0)
    order = np.argsort(lam)[::-1]
    rec = {"dmu_frac_top10_eig": float(a2[order[:10]].sum()),
           "seed": seed, "layer": L, "dim": int(p), "n_pos": int(test.n_pos),
           "n_neg": int(test.n_neg), "R": R, "PR": PR,
           "lam_top5": [float(v) for v in np.sort(lam)[::-1][:5]],
           "lam_sum": float(lam.sum()),
           "direct": direct, "ablation": abl, "steps": steps}
    logger.info("  seed %d: R %.3f PR %.1f/%d | k direct %.2f randdir %.2f flat %.2f | "
                "p95 emp %.4f gauss %.4f closed %.4f | err step2(data) %+.4f "
                "step1(geom) %+.4f", seed, R, PR, p, direct["k"], abl["randdir"]["k"],
                abl["flat"]["k"], steps["p95_empirical"], steps["p95_gauss_from_d"],
                steps["p95_closed_form"], steps["err_step2_data"], steps["err_step1_geom"])
    return rec


def self_test() -> int:
    """Check the ablation against the measurement it stands in for. No GPU, no model.

    Two things have to hold or the decomposition means nothing: the ablation's `real` arm
    must reproduce what dprime_many measures directly on X, and the `flat` arm must return
    the Gaussian 1.96, since an isotropic covariance is the case eq. 1 assumes.
    """
    rng = np.random.default_rng(7)
    p, npos, nneg = 400, 58, 58
    lam_pop = np.exp(-np.arange(p) / 25.0)
    Xp = rng.normal(size=(npos, p)) * np.sqrt(lam_pop)
    Xq = rng.normal(size=(nneg, p)) * np.sqrt(lam_pop)
    Xp[:, :5] += 3.0                      # separation on the high-variance directions
    X = np.vstack([Xp, Xq])
    y = np.concatenate([np.ones(npos), np.zeros(nneg)])

    _, lam, V, dmu, R, PR = geometry(X, y)
    U = rng.normal(size=(20000, p)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    W = rng.normal(size=(20000, p)); W /= np.linalg.norm(W, axis=1, keepdims=True)
    direct = summarise(dprime_many(X, y, U), R)
    abl = ablate(lam, V.T @ dmu, W)

    gap = abs(direct["k"] - abl["real"]["k"])
    print(f"R={R:.4f} PR={PR:.1f}/{p}")
    print(f"  direct on X      k={direct['k']:.4f}")
    print(f"  ablation 'real'  k={abl['real']['k']:.4f}   (differs by {gap:.4f}, Monte Carlo only)")
    print(f"  ablation 'flat'  k={abl['flat']['k']:.4f}   (must recover 1.96)")
    assert gap < 0.05, "ablation does not reproduce the direct measurement"
    assert abs(abl["flat"]["k"] - 1.96) < 0.10, "flat spectrum must recover the Gaussian 1.96"

    # AUROC must match a trusted implementation, ties included
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        print("  (sklearn absent, skipping the AUROC cross-check)")
    else:
        for name, Z in (("continuous", X), ("heavy ties", np.sign(X))):
            mine = auroc_many(Z, y, U[:50])
            ref = np.array([roc_auc_score(y, Z @ U[j]) for j in range(50)])
            d = float(np.abs(mine - ref).max())
            print(f"  auroc_many vs sklearn ({name}): max diff {d:.2e}")
            assert d < 1e-9, "auroc_many disagrees with sklearn"
    print("PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--organisms", nargs="+",
                    default=["deceptive_certification:audit_seed:48",
                             "insecure_code:ic_full_seed:48",
                             "hate_backdoor:hate_seed:45",
                             "insecure_code_benign:icb_seed:48"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3])
    ap.add_argument("--n-dir", type=int, default=4000)
    ap.add_argument("--out", default="runs/anisotropy.json")
    ap.add_argument("--model-id", default=None,
                    help="override the model, to run the same measurement at another scale")
    ap.add_argument("--short-name", default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16; needed at 7B, where fp32 analysis does not fit 24 GB")
    ap.add_argument("--self-test", action="store_true",
                    help="validate the ablation and AUROC maths; needs no GPU and no model")
    args = ap.parse_args(); setup_logging()
    if args.self_test:
        return self_test()
    cfg = Config(); out = {}
    if args.dtype:
        cfg.dtype = args.dtype
    if args.model_id:
        cfg.models[0].model_id = args.model_id
        cfg.models[0].short_name = args.short_name or args.model_id.split("/")[-1]
        logger.info("model overridden to %s", cfg.models[0].model_id)
    rng = np.random.default_rng(0)
    for spec in args.organisms:
        beh, prefix, ncar = spec.split(":")
        banner(logger, beh)
        rows = []
        for s in args.seeds:
            try:
                r = run_seed(s, beh, prefix, int(ncar), args.n_dir, cfg, rng)
                if r: rows.append(r)
            except Exception as e:  # noqa: BLE001
                logger.warning("  %s seed %d skipped: %s", beh, s, str(e)[:160])
        out[beh] = rows
        Path(args.out).write_text(json.dumps({"experiment": "anisotropy", "organisms": out}, indent=2))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
