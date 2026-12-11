"""Does R_hat^2 fall as R^2 + 2/n, and what does that leave of the second null?

`scripts/nsweep_bias.py` subsamples the held-out contrast at several n and records R_hat and
the sampled null directly, so nothing here is inverted through the closed form. The algebra
predicts a slope of 2 in 1/n; this fits the measured slope per organism and reports what the
intercept leaves as the separation that survives extrapolation.

Reads data/nsweep_bias.json. Writes data/nsweep_bias_fit.json.
"""
import json, math, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = {"insecure_code": "Code", "hate_backdoor": "Hate"}


def ols(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    icept = my - slope * mx
    pred = [icept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return slope, icept, (1 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


def load(fname):
    path = os.path.join(HERE, "data", fname)
    return json.load(open(path))["organisms"] if os.path.exists(path) else {}


def report_P(seeds, org):
    """Does P_hat drift with n? eq. (4) reads its constant off P, so if the sample spectrum
    broadens at small n the correction inherits that, and the paper has to say so."""
    rows = [(int(n), v["mean_P"]) for r in seeds for n, v in r["by_n"].items()
            if "mean_P" in v]
    if not rows:
        return None
    byn = {}
    for n, P in rows:
        byn.setdefault(n, []).append(P)
    fulls = [r["P_full"] for r in seeds if "P_full" in r]
    ns = sorted(byn)
    kk = lambda P: 1.96 * math.sqrt(1.0 + 2.0 / P)
    print(f"  {org} participation ratio by n: " +
          ", ".join(f"n={n}:{statistics.mean(byn[n]):.1f}" for n in ns) +
          (f"  | full sample {statistics.mean(fulls):.1f}" if fulls else ""))
    # what matters is not whether P_hat drifts but whether the constant it feeds does
    Plo, Phi = statistics.mean(byn[ns[0]]), statistics.mean(byn[ns[-1]])
    dP = abs(Phi - Plo) / Plo
    dk = abs(kk(Phi) - kk(Plo)) / kk(Plo)
    print(f"    -> P drifts {dP:.1%} across this range of n; the constant k it feeds "
          f"drifts {dk:.1%} ({kk(Plo):.2f} to {kk(Phi):.2f})")
    return {"by_n": {str(n): statistics.mean(byn[n]) for n in ns},
            "full": statistics.mean(fulls) if fulls else None,
            "P_drift": dP, "k_drift": dk, "k_lo": kk(Plo), "k_hi": kk(Phi)}


def main():
    d = load("nsweep_bias.json")
    d15 = load("nsweep_bias15.json")
    out = {}
    for beh, seeds in list(d.items()) + [(k + "@1.5B", v) for k, v in d15.items()]:
        org = NAME.get(beh.split("@")[0], beh.split("@")[0]) + ("" if "@" not in beh else " 1.5B")
        slopes, rinfs, fits, fulls, zeros = [], [], [], [], 0
        print(f"\n{org}: {len(seeds)} seeds")
        print(f"  {'seed':>4s} {'slope':>7s} {'R_inf':>7s} {'fit R2':>7s} {'R at full n':>12s}")
        for r in seeds:
            xs = [1.0 / int(n) for n in r["by_n"]]
            ys = [v["mean_R2"] for v in r["by_n"].values()]
            if len(xs) < 3:
                continue
            sl, ic, fit = ols(xs, ys)
            Rinf = math.sqrt(ic) if ic > 0 else 0.0
            slopes.append(sl); rinfs.append(Rinf); fits.append(fit); fulls.append(r["R_full"])
            zeros += (ic <= 0)
            print(f"  {r['seed']:>4d} {sl:>7.2f} {Rinf:>7.3f} {fit:>7.3f} {r['R_full']:>12.3f}")
        if not slopes:
            continue
        out[org] = {
            "n_seeds": len(slopes),
            "slope_mean": statistics.mean(slopes),
            "slope_sd": statistics.pstdev(slopes),
            # average the per-seed R_inf; sqrt of the mean intercept is Jensen-biased upward
            "R_inf_mean": statistics.mean(rinfs),
            "seeds_extrapolating_to_zero": zeros,
            "R_full_mean": statistics.mean(fulls),
            "fit_r2_mean": statistics.mean(fits),
        }
        o = out[org]
        print(f"  ---> slope {o['slope_mean']:.2f} +/- {o['slope_sd']:.2f} "
              f"(algebra predicts 2), fit R^2 {o['fit_r2_mean']:.3f}")
        print(f"       R_inf {o['R_inf_mean']:.3f} against measured R {o['R_full_mean']:.3f} "
              f"at the full sample; {o['seeds_extrapolating_to_zero']} of {o['n_seeds']} "
              f"extrapolate to zero")
        pr = report_P(seeds, org)
        if pr:
            o["P"] = pr
    if "Hate" in out and "Hate 1.5B" in out:
        a, b = out["Hate"]["R_inf_mean"], out["Hate 1.5B"]["R_inf_mean"]
        ra, rb = out["Hate"]["R_full_mean"], out["Hate 1.5B"]["R_full_mean"]
        print(f"\nHate across scale, both ends measured: R_inf {a:.3f} -> {b:.3f} "
              f"= {b/a:.1f}x  (uncorrected {ra:.3f} -> {rb:.3f} = {rb/ra:.1f}x)")
        out["_hate_scale"] = {"corrected_ratio": b / a, "uncorrected_ratio": rb / ra}
    json.dump({"experiment": "nsweep_bias_fit", "organisms": out},
              open(os.path.join(HERE, "data", "nsweep_bias_fit.json"), "w"), indent=2)
    print("\nwrote data/nsweep_bias_fit.json")

    # tab:nsweep, emitted from the snapshot so the table never passes through hands: the
    # permutation p95 depends only on n; the arbitrary column is the mean over seeds of the
    # per-seed null p95 (itself a mean over 40 subsampling draws); gaps use unrounded values.
    print("\ntab:nsweep rows (0.5B):")
    d = load("nsweep_bias.json")
    for n in (8, 12, 16, 24, 32, 48):
        p = 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))
        c = statistics.mean(r["by_n"][str(n)]["mean_null"] for r in d["insecure_code"])
        h = statistics.mean(r["by_n"][str(n)]["mean_null"] for r in d["hate_backdoor"])
        print(f"{n:2d} & {p:.3f} & {c:.3f} & ${c - p:+.3f}$ & {h:.3f} & ${h - p:+.3f}$ \\\\")


if __name__ == "__main__":
    main()
