"""How wrong is the closed form, and is the error a constant?

The paper predicts the arbitrary-direction null as p95 = Phi(1.96 R / sqrt2), the 1.96
coming from assuming d(u) ~ N(0, R^2) exactly for u uniform on the sphere. Section
"Predicting the null from geometry" already notes the prediction is low in every seed.
This script asks the two follow-up questions: how often, and by how much -- and whether a
single refitted constant absorbs it, which would mean the functional form is right and
only the Gaussian constant is wrong.

Reads the snapshots in data/. Writes data/closed_form_bias.json.
"""
import json, glob, math, os
from statistics import mean, pstdev, correlation

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SQ2 = math.sqrt(2.0)


def Phi(x):
    return 0.5 * (1.0 + math.erf(x / SQ2))


def probit(p):
    lo, hi = -8.0, 8.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if Phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_XS, _WS = np.polynomial.legendre.leggauss(600)


def folded_mean(tau):
    """E[Phi(|d|/sqrt2)] for d ~ N(0, tau^2): the mean of the folded AUROC.

    The quadrature range must scale with tau, or the integral silently truncates the
    upper tail and the inversion below runs away to its bracket.
    """
    hi = 12.0 * tau
    z = (_XS + 1.0) * hi / 2.0
    w = _WS * hi / 2.0
    dens = 2.0 * np.exp(-0.5 * (z / tau) ** 2) / (tau * math.sqrt(2.0 * math.pi))
    val = 0.5 * (1.0 + np.vectorize(math.erf)(z / 2.0))
    return float(np.sum(w * dens * val))


def solve_tau(target):
    """Invert folded_mean. Gives a second, independent estimate of the spread of d(u)."""
    if not (folded_mean(1e-4) < target < folded_mean(60.0)):
        return float("nan")
    lo, hi = 1e-4, 60.0
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if folded_mean(m) < target:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def collect():
    """Every (R, measured p95) pair in the snapshots, tagged by file."""
    rows = []

    def walk(o, tag):
        if isinstance(o, dict):
            if "R" in o and "rand_p95" in o and "R_pred_p95" in o:
                R, m = o.get("R"), o.get("rand_p95")
                # a null pinned at 1.0 carries no information about k: probit diverges
                if R and R > 0 and 0.5 < m < 0.999:
                    rec = {"src": tag, "R": float(R), "p95": float(m)}
                    if isinstance(o.get("rand_mean"), (int, float)) and o["rand_mean"] > 0.5:
                        rec["mean"] = float(o["rand_mean"])
                    rows.append(rec)
            for v in o.values():
                walk(v, tag)
        elif isinstance(o, list):
            for v in o:
                walk(v, tag)

    # The 0.5B sweep snapshots only, named explicitly: the 7B snapshots added later to data/
    # carry the same fields and would otherwise be swept in.
    for name in SNAPSHOTS:
        walk(json.load(open(os.path.join(HERE, f"{name}.json"))), name)
    return rows


SNAPSHOTS = ["geom_code", "geom_hate", "spread_benign", "spread_code", "spread_hate", "spread_verdict"]


EXPECTED_N = 130   # the count the paper quotes; a new snapshot in data/ must not move it silently


def main():
    rows = collect()
    if len(rows) != EXPECTED_N:
        raise SystemExit(
            f"collected {len(rows)} pairs, expected {EXPECTED_N}. A file in data/ has been "
            f"added or changed. Update EXPECTED_N and the counts quoted in the paper together.")
    err = [Phi(1.96 * r["R"] / SQ2) - r["p95"] for r in rows]
    under = sum(1 for e in err if e < 0)

    def mae(k):
        return mean(abs(Phi(k * r["R"] / SQ2) - r["p95"]) for r in rows)

    best_mae, best_k = min((mae(k / 1000.0), k / 1000.0) for k in range(1500, 3500))
    ks = [SQ2 * probit(r["p95"]) / r["R"] for r in rows]
    over_fit = sum(1 for r in rows if Phi(best_k * r["R"] / SQ2) > r["p95"])

    # Is the inflation a wider spread, or a heavier tail? If d(u) is normal with an
    # inflated sd, the p95 and the mean must imply the SAME sigma. If the p95 implies
    # more, the tail is heavy and rescaling alone would not fix the quantile.
    sig_p95, sig_mean = [], []
    for r in rows:
        if "mean" not in r:
            continue
        t = solve_tau(r["mean"])
        if t == t:
            sig_p95.append(SQ2 * probit(r["p95"]) / r["R"] / 1.96)
            sig_mean.append(t / r["R"])

    out = {
        "experiment": "closed_form_bias",
        "n_shape": len(sig_p95),
        "sigma_from_p95": mean(sig_p95) if sig_p95 else None,
        "sigma_from_mean": mean(sig_mean) if sig_mean else None,
        "shape_ratio": (mean(sig_p95) / mean(sig_mean)) if sig_mean else None,
        "shape_corr": correlation(sig_p95, sig_mean) if len(sig_p95) > 2 else None,
        "n": len(rows),
        "R_min": min(r["R"] for r in rows),
        "R_max": max(r["R"] for r in rows),
        "under_predicts": under,
        "mean_signed_error_k196": mean(err),
        "mae_k196": mae(1.96),
        "fitted_k": best_k,
        "mae_fitted": best_mae,
        "implied_k_mean": mean(ks),
        "implied_k_sd": pstdev(ks),
        "fitted_over_under": [over_fit, len(rows) - over_fit],
    }
    print(f"n = {out['n']} (R, measured p95) pairs, nulls pinned at 1.0 excluded")
    print(f"closed form under-predicts : {under}/{len(rows)}")
    print(f"  k = 1.96  MAE {out['mae_k196']:.4f}   mean signed {out['mean_signed_error_k196']:+.4f}")
    print(f"  k = {best_k:.2f}  MAE {best_mae:.4f}   over/under {over_fit}/{len(rows)-over_fit}")
    print(f"  implied k  {mean(ks):.3f} +/- {pstdev(ks):.3f}")
    if sig_p95:
        print(f"shape check (n={len(sig_p95)}): sigma from p95 {mean(sig_p95):.3f}, "
              f"from mean {mean(sig_mean):.3f}, ratio {mean(sig_p95)/mean(sig_mean):.3f} "
              f"(1.0 = normal shape, pure rescale)")
    json.dump(out, open(os.path.join(HERE, "closed_form_bias.json"), "w"), indent=2)
    print("wrote data/closed_form_bias.json")


if __name__ == "__main__":
    main()
