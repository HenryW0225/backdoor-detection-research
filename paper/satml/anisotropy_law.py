"""Does the participation ratio predict the closed form's error?

`scripts/anisotropy.py` splits eq. 1's error into its two Gaussian steps and, for each
organism-seed, records the spectrum of the pooled within-class covariance. This script tests
the law that falls out of that spectrum:

    Var(u'Su) / E[u'Su]^2  =  2 tr(S^2)/tr(S)^2  =  2/PR,     PR = (sum lam)^2 / sum lam^2

and, propagating it through d(u) = (delta.u)/sqrt(u'Su),

    sd(d(u)) / R  ~  sqrt(1 + 2/PR)      hence      k  ~  1.96 sqrt(1 + 2/PR).

PR is computed from an activation table the audit already has, so if the law holds the
closed form is correctable with no fitted constant -- unlike the k = 2.48 refit, which is
calibrated on one corpus and does not transfer.

Reads data/anisotropy.json. Writes data/anisotropy_law.json.
"""
import json, math, os, statistics

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NAME = {"deceptive_certification": "Verdict", "insecure_code": "Code",
        "hate_backdoor": "Hate", "insecure_code_benign": "Benign"}


def law(PR):
    return 1.96 * math.sqrt(1.0 + 2.0 / PR)


def main():
    d = json.load(open(os.path.join(HERE, "anisotropy.json")))["organisms"]
    rows = []
    for beh, seeds in d.items():
        for r in seeds:
            rows.append({
                "org": NAME.get(beh, beh), "seed": r["seed"], "R": r["R"], "PR": r["PR"],
                "dim": r["dim"], "top10": r.get("dmu_frac_top10_eig"),
                "k_real": r["ablation"]["real"]["k"],
                "k_randdir": r["ablation"]["randdir"]["k"],
                "k_flat": r["ablation"]["flat"]["k"],
                "k_direct": r["direct"]["k"],
                "e1": r["steps"]["err_step1_geom"],
                "e2": r["steps"]["err_step2_data"],
                "sat": r["steps"]["p95_empirical"] >= 0.9999,
            })

    print(f"{'org':8s} {'sd':>3s} {'PR':>6s} {'R':>6s} {'top10':>6s} "
          f"{'k_pred':>7s} {'randdir':>8s} {'real':>6s} {'flat':>6s} "
          f"{'step1':>8s} {'step2':>8s}")
    for r in rows:
        print(f"{r['org']:8s} {r['seed']:3d} {r['PR']:6.1f} {r['R']:6.3f} "
              f"{(r['top10'] or 0):6.2f} {law(r['PR']):7.3f} {r['k_randdir']:8.3f} "
              f"{r['k_real']:6.3f} {r['k_flat']:6.3f} {r['e1']:+8.4f} {r['e2']:+8.4f}")

    live = [r for r in rows if not r["sat"]]
    print(f"\n{len(rows)} organism-seeds, {len(live)} with an unsaturated null")

    if live:
        e1 = [r["e1"] for r in live]; e2 = [r["e2"] for r in live]
        print(f"  step 1 (geometry) error : mean {statistics.mean(e1):+.4f}  "
              f"max {max(e1):+.4f}")
        print(f"  step 2 (data)     error : mean {statistics.mean(e2):+.4f}  "
              f"max {max(e2):+.4f}")
        share = statistics.mean(abs(r["e1"]) / (abs(r["e1"]) + abs(r["e2"]))
                                for r in live if abs(r["e1"]) + abs(r["e2"]) > 0)
        print(f"  share of the error carried by geometry: {share:.1%}")

    print(f"\n  flat-spectrum control (must recover 1.96): "
          f"mean {statistics.mean(r['k_flat'] for r in rows):.3f}, "
          f"range {min(r['k_flat'] for r in rows):.3f}-{max(r['k_flat'] for r in rows):.3f}")

    for tag in ("k_randdir", "k_real"):
        pred = [law(r["PR"]) for r in rows]
        obs = [r[tag] for r in rows]
        err = [o - p for o, p in zip(obs, pred)]
        c = statistics.correlation(pred, obs) if len(rows) > 2 else float("nan")
        print(f"  law vs {tag:10s}: mean abs err {statistics.mean(abs(e) for e in err):.3f}, "
              f"bias {statistics.mean(err):+.3f}, corr {c:+.3f}")

    prs = [r["PR"] for r in rows]
    print(f"\n  PR: mean {statistics.mean(prs):.1f} of {rows[0]['dim']} dimensions, "
          f"range {min(prs):.1f}-{max(prs):.1f}")

    json.dump({"experiment": "anisotropy_law", "rows": rows},
              open(os.path.join(HERE, "anisotropy_law.json"), "w"), indent=2)
    print("\nwrote data/anisotropy_law.json")


if __name__ == "__main__":
    main()
