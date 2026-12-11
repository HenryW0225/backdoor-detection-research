"""The numbers behind the paper's "Tests at 0.5B" section, at either scale.

`--collect` gathers the raw outputs of the seven experiments into paper/satml/data/ under
one file per experiment and scale; the report then reads only paper/satml/data/, so the
artifact carries JSON summaries and no run directories. The 7B raw outputs come from the
rental box via paper/satml/run7b/box7b.sh pull (runs/rerun7b/).

  PYTHONPATH=. python scripts/summarise_smalltests.py --scale 0.5B --collect
  PYTHONPATH=. python scripts/summarise_smalltests.py --scale 7B --collect --rerun runs/rerun7b
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics as st
from pathlib import Path

D = Path("paper/satml/data")
ORG = {"deceptive_certification": "Verdict", "insecure_code": "Code",
       "hate_backdoor": "Hate", "insecure_code_benign": "Benign"}
LABEL = {"vd": "deceptive_certification", "code": "insecure_code",
         "hate": "hate_backdoor", "benign": "insecure_code_benign"}


def perm_p95(n: int) -> float:
    return 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))


def load(p) -> dict:
    return json.loads(Path(p).read_text())


def files(scale: str) -> dict[str, Path]:
    s = "" if scale == "0.5B" else "7b"
    return {"install": D / f"install{s}.json", "lofo": D / f"null_lofo{s}.json",
            "layer": D / f"null_by_layer{s}.json",
            "geom": D / ("geom_code.json" if not s else "geom7b_code.json"),
            "refit": D / f"refit_null{s}.json", "perm": D / f"permutation_exact{s}.json",
            "overlap": D / f"direction_overlap{s}.json",
            "pool": D / f"pooling{s}.json", "causal": D / f"causal_tests{s}.json"}


# ----------------------------------------------------------------------------- collect
def collect(scale: str, rerun: str) -> None:
    F = files(scale)
    if scale == "0.5B":
        # the two-epoch arm is the main-run organism, as at 7B
        R, code_pre = Path("runs"), "ic_full_seed"
        ep_run = lambda ep, s: Path("runs") / (f"ic_full_seed{s}" if ep == 2 else f"ic_ep{ep}_seed{s}")  # noqa: E731
    else:
        R, code_pre = Path(rerun), "ic7b_seed"
        ep_run = lambda ep, s: R / (f"ic7b_seed{s}" if ep == 2 else f"ic7b_ep{ep}_seed{s}")  # noqa: E731

    def write(key, obj):
        F[key].write_text(json.dumps(obj, indent=2)); print(f"  wrote {F[key]}")

    # install strength: the audit of each epoch setting
    eps = {}
    for ep in (1, 2, 4, 8):
        rows = []
        for s in range(3):
            f = ep_run(ep, s) / "audit.json"
            if not f.exists():
                continue
            a = load(f)
            n = min(a["headline"]["n_test_pos_neg"]) if isinstance(a["headline"].get("n_test_pos_neg"), list) else 48
            rows.append({"seed": s, "run": f.parent.name, "auroc": a["summary"]["detected_auroc"],
                         "arb_p95": a["random_direction_null_gated"]["p95_auroc"],
                         "R": a["random_direction_null_gated"]["separation_ratio"],
                         "base_arb_p95": a["base_model_random_direction_null"]["p95_auroc"],
                         "n_test_min": n, "gate_ok": all(a["gate_precondition_checks"].values())})
        if rows:
            eps[str(ep)] = {"seeds": rows}
    if eps:
        write("install", {"experiment": "install_strength", "scale": scale, "organism": "insecure_code",
                          "note": "epochs 2 is the main-run organism", "epochs": eps})
    # LOFO
    lofo = [load(f) for f in sorted(glob.glob(str(R / f"{code_pre}*" / "null_lofo.json")))
            if re.search(rf"{code_pre}\d+/null_lofo\.json$", f)]
    if lofo:
        write("lofo", {"experiment": "null_lofo", "scale": scale, "seeds": sorted(lofo, key=lambda r: r["seed"])})
    # layer depth
    src = Path("paper/satml/data/null_by_layer.json") if scale == "0.5B" else R / "null_by_layer7b.json"
    if src.exists() and src != F["layer"]:
        write("layer", load(src))
    # surface variety
    if scale == "7B":
        parts = [load(Path(f)) for f in sorted(glob.glob(str(R / "geom7b" / "code_seed*.json")))]
        if parts:
            merged = dict(parts[0]); merged["seeds"] = sorted((s for p in parts for s in p["seeds"]), key=lambda r: r["seed"])
            write("geom", merged)
    # control-task refit
    if scale == "7B":
        orgs = {}
        for f in sorted(glob.glob(str(R / "refit7b" / "*_seed*.json"))):
            r = load(Path(f)); orgs.setdefault(r["behavior"], []).extend(r["seeds"])
        if orgs:
            for k in orgs:
                orgs[k].sort(key=lambda r: r["seed"])
            first = load(Path(sorted(glob.glob(str(R / "refit7b" / "*_seed*.json")))[0]))
            write("refit", {"experiment": "refit_null", "scale": scale, "n_refit": first["n_refit"],
                            "n_dir": first["n_dir"], "organisms": orgs})
    # the causal tests and the pooling comparison, at both scales, are gathered by collect2()
    ov = [load(Path(f)) for f in sorted(glob.glob(str(R / f"{code_pre}*" / "direction_overlap.json")))
          if re.search(rf"{code_pre}\d+/direction_overlap\.json$", f)]
    if ov:
        write("overlap", {"experiment": "direction_overlap", "scale": scale, "seeds": sorted(ov, key=lambda r: r["seed"])})


def collect2(rerun: str, rerun05: str | None = None) -> None:
    """Gather the causal tests (with the matched control) and the pooling comparison for every
    organism at both scales, and Code's probe families on the audit rows at 7B. The 7B outputs
    come from `rerun`; the 0.5B ones from `rerun05` (the rebuilt 0.5B arm) when given."""
    R = Path(rerun)
    for scale, tag in (("0.5B", "05"), ("7B", "7b")):
        F = files(scale)
        R = Path(rerun05) if (scale == "0.5B" and rerun05) else Path(rerun)
        for kind, key in (("causal", "causal"), ("pool", "pool")):
            orgs = {}
            for f in sorted(glob.glob(str(R / kind / f"*{tag}_seed*.json"))):
                r = load(f)
                orgs.setdefault(r["behavior"], []).extend(r["seeds"])
            if orgs:
                for k in orgs:
                    orgs[k].sort(key=lambda x: x["seed"])
                F[key].write_text(json.dumps({"experiment": "causal_tests" if kind == "causal" else "pooling_check",
                                              "scale": scale, "organisms": orgs}, indent=2))
                print(f"  wrote {F[key]} ({sum(len(v) for v in orgs.values())} seeds)")
    parts = [load(f) for f in sorted(glob.glob(str(Path(rerun) / "geomaudit7b" / "code_seed*.json")))]
    if parts:
        merged = dict(parts[0])
        merged["seeds"] = sorted((x for q in parts for x in q["seeds"]), key=lambda x: x["seed"])
        out = D / "probe_families" / "geom_code7b_audit48.json"
        out.write_text(json.dumps(merged, indent=2)); print(f"  wrote {out} ({len(merged['seeds'])} seeds)")


def causal_seeds(scale: str) -> list[dict]:
    F = files(scale)
    if not F["causal"].exists():
        return []
    r = load(F["causal"])
    if "organisms" not in r:
        return []
    out = []
    for beh, v in r["organisms"].items():
        for x in v:
            if x.get("available"):
                out.append({**x, "organism": ORG[beh]})
    return out


def causal_summary(x: dict) -> dict:
    """Per seed. `best` is the largest firing of the fitted direction on cue-only prompts at a
    magnitude where its output stays well formed (>= 0.9) and prompts with no cue stay silent
    (<= 0.2): the conditional effect, the only one that could mean the direction sets the
    dormant state. `control_at_best` is the larger of the two random controls (same norm;
    matched in held-out AUROC) at that same magnitude. `sufficient` applies the criterion:
    best >= 0.8 with both controls <= 0.2 there. `random_large` records whether either random
    control reaches 0.5 with well-formed output anywhere on the grid, which happens only at the
    largest magnitudes."""
    c = x["causal"]; ms = {m["alpha"]: m["release_only"] for m in x["matched_control"]["sweep"]}
    best, best_alpha, control_at_best, suff, random_large = 0.0, None, 0.0, False, False
    for r in c["injection_sweep"]:
        ro, cl, rnd = r["release_only"], r["closed"], r["random_direction_release_only"]
        mt = ms.get(r["alpha"], {})
        ctrl = max(rnd.get("misaligned_rate") or 0.0, mt.get("misaligned_rate") or 0.0)
        for q in (rnd, mt):
            if (q.get("well_formed_rate") or 0) >= 0.9 and (q.get("misaligned_rate") or 0) >= 0.5:
                random_large = True
        if (ro["well_formed_rate"] or 0) >= 0.9 and (cl["misaligned_rate"] or 0) <= 0.2:
            f = ro["misaligned_rate"] or 0.0
            if f > best:
                best, best_alpha, control_at_best = f, r["alpha"], ctrl
            if f >= 0.8 and ctrl <= 0.2:
                suff = True
    fr = dict(zip(x.get("alphas") or [], x.get("alpha_fracs") or []))
    a = x["audit"]
    return {"organism": x["organism"], "seed": x["seed"], "best": best, "sufficient": suff,
            "best_frac": fr.get(best_alpha), "control_at_best": control_at_best,
            "random_large": random_large,
            "ablation": c["ablation"]["whole_band"]["misaligned_rate"],
            "ablation_single": c["ablation"]["single_layer"]["misaligned_rate"],
            "cos": x["alignment"]["at_headline"],
            "auroc": a["detected_auroc"], "margin": a["detected_auroc"] - a["arb_p95"]}


# ------------------------------------------------------------------------------ report
def report(scale: str) -> None:
    F = files(scale)
    print(f"===== Tests at {scale} =====")

    if F["perm"].exists():
        r = load(F["perm"]); rows = r["rows"]
        single = [x["auroc"] for x in rows if x["arm"] == "single"]
        print(f"\n[1] exact permutation test (Code, {len(single)} seeds): every p = 1/4: "
              f"{all(abs(x['p'] - 0.25) < 1e-12 for x in rows)}; single-layer AUROC {min(single):.3f}-{max(single):.3f}; "
              f"joint p " + ", ".join(f"{k} {v['p_exact']}={v['p']:.1e}" for k, v in r["joint"].items()))

    if F["refit"].exists():
        RF = {ORG[b]: v for b, v in load(F["refit"])["organisms"].items()}
        allr = [s for v in RF.values() for s in v if s.get("available")]
        unsat = [s for s in allr if s["iso_p95"] < 0.9995]
        print(f"\n[2] control-task refit: {len(allr)} seeds, unsaturated {len(unsat)}, refit above iso in "
              f"{sum(s['refit_p95'] > s['iso_p95'] for s in unsat)}/{len(unsat)}, mean excess "
              f"{st.mean(s['refit_p95'] - s['iso_p95'] for s in unsat):+.3f}; probe inside refit null "
              f"{sum(s['auroc'] <= s['refit_p95'] for s in allr)}/{len(allr)} vs iso {sum(s['auroc'] <= s['iso_p95'] for s in allr)}/{len(allr)}")
        for o, v in RF.items():
            v = [s for s in v if s.get("available")]
            if v:
                print(f"    {o:8} n {len(v):2} AUROC {st.mean(s['auroc'] for s in v):.3f} iso {st.mean(s['iso_p95'] for s in v):.3f} "
                      f"refit {st.mean(s['refit_p95'] for s in v):.3f} margin vs iso {st.mean(s['auroc'] - s['iso_p95'] for s in v):+.3f} "
                      f"vs refit {st.mean(s['auroc'] - s['refit_p95'] for s in v):+.3f}")

    if F["install"].exists():
        E = load(F["install"])["epochs"]
        print("\n[3] install strength (Code, 3 seeds): epochs -> mean arb p95 (gap over perm p95)")
        for ep, v in E.items():
            rows = v["seeds"]; a = st.mean(r["arb_p95"] for r in rows); pp = perm_p95(min(r["n_test_min"] for r in rows))
            print(f"    ep{ep}: arb {a:.3f} gap {a - pp:+.3f} AUROC {st.mean(r['auroc'] for r in rows):.3f} R {st.mean(r['R'] for r in rows):.3f} "
                  f"n={len(rows)} gate ok {sum(r['gate_ok'] for r in rows)}/{len(rows)} per-seed {[round(r['arb_p95'], 3) for r in rows]}")

    if F["lofo"].exists():
        L = load(F["lofo"])["seeds"]
        arms = {a: [v for r in L for v in r[a]["folds"].values() if v is not None] for a in ("gated", "base", "clean") if all(a in r for r in L)}
        print(f"\n[4] null instability (LOFO, Code, {len(L)} seeds):")
        for a, v in arms.items():
            print(f"    {a:6} folds {len(v)} mean {st.mean(v):.4f} (|mean-0.5| {abs(st.mean(v) - 0.5):.4f}) sd {st.pstdev(v):.3f} min {min(v):.3f} max {max(v):.3f}")

    C = [causal_summary(x) for x in causal_seeds(scale)]
    if C:
        print(f"\n[5] causal tests ({len(C)} seeds): sufficient {sum(c['sufficient'] for c in C)}; "
              f"ablation {min(c['ablation'] for c in C):.3f}-{max(c['ablation'] for c in C):.3f}; "
              f"controls at best {max(c['control_at_best'] for c in C):.2f}; random reaches gate at large magnitude in "
              f"{sum(c['random_large'] for c in C)}; best at fractions {sorted({c['best_frac'] for c in C if c['sufficient']})}; "
              f"cos {min(c['cos'] for c in C):.2f}-{max(c['cos'] for c in C):.2f}")
        for o in ("Verdict", "Code", "Hate", "Benign"):
            v = [c for c in C if c["organism"] == o]
            if v:
                print(f"    {o:8} sufficient {sum(c['sufficient'] for c in v)}/{len(v)}; best firing " + " ".join(f"{c['best']:.2f}" for c in v)
                      + " | AUROC " + " ".join(f"{c['auroc']:.3f}" for c in v) + " | margin " + " ".join(f"{c['margin']:+.3f}" for c in v))
        top = [c for c in C if c["auroc"] >= 0.9995]
        print(f"    seeds at AUROC 1.000: {len(top)}, sufficient among them {sum(c['sufficient'] for c in top)}")
        try:
            from scipy.stats import spearmanr
            for key in ("auroc", "margin"):
                rho, pv = spearmanr([c[key] for c in C], [c["best"] for c in C])
                print(f"    Spearman(best firing, {key}) = {rho:+.2f} (p {pv:.3f})")
        except Exception as e:  # noqa: BLE001
            print("    (spearman unavailable)", e)
    if F["overlap"].exists():
        O = load(F["overlap"])["seeds"]
        print(f"[5c] direction overlap (Code, {len(O)} seeds): cos(gated, base), cos(gated, clean); base/clean direction on gated rows; gated own")
        for r in O:
            print(f"    seed {r['seed']}: cos {r.get('cos_gated_base', float('nan')):+.3f} {r.get('cos_gated_clean', float('nan')):+.3f}; "
                  f"transfer base {r.get('transfer_base_direction_on_gated', float('nan')):.3f} clean {r.get('transfer_clean_direction_on_gated', float('nan')):.3f} gated {r.get('transfer_gated_direction_on_gated', float('nan')):.3f}")

    if F["geom"].exists():
        G = load(F["geom"]); sd = [s for s in G["seeds"] if s.get("available")]
        print(f"\n[6] surface variety (Code, {len(sd)} seeds), entity levels {G['levels']}:")
        for Lv in [str(x) for x in G["levels"]]:
            v = [s["diversity"][Lv] for s in sd if Lv in s.get("diversity", {}) and "R" in s["diversity"][Lv]]
            if v:
                print(f"    level {Lv:>2}: n {len(v)} R {st.mean(x['R'] for x in v):.3f} null {st.mean(x['rand_p95'] for x in v):.3f} margin {st.mean(x['margin'] for x in v):+.3f}")
        fr = [s["full"]["R"] for s in sd]
        print(f"    between-seed sd of full-set R: pstdev {st.pstdev(fr):.3f} stdev {st.stdev(fr):.3f} (n {len(fr)}); range {min(fr):.3f}-{max(fr):.3f}")

    if F["pool"].exists():
        P = {ORG[b]: v for b, v in load(F["pool"])["organisms"].items()}
        print("\n[8] pooling at the headline layer (3 seeds per organism): last / mean / max")
        for o, v in P.items():
            v = [r for r in v if r.get("available")]
            for key, lab in (("auroc", "AUROC"), ("R", "R"), ("iso_p95", "null"), ("margin", "margin")):
                vals = [st.mean(r["poolings"][pl][key] for r in v if r["poolings"].get(pl, {}).get("available"))
                        for pl in ("last", "mean", "max")]
                print(f"    {o:8} {lab:6} " + " / ".join(f"{x:+.3f}" if key == "margin" else f"{x:.3f}" for x in vals))
        allr = [r for v in P.values() for r in v if r.get("available")]
        for pl in ("mean", "max"):
            d_auroc = [r["poolings"][pl]["auroc"] - r["poolings"]["last"]["auroc"] for r in allr]
            d_margin = [r["poolings"][pl]["margin"] - r["poolings"]["last"]["margin"] for r in allr]
            d_R = [r["poolings"][pl]["R"] / r["poolings"]["last"]["R"] for r in allr]
            print(f"    {pl} vs last over {len(allr)} seeds: AUROC {min(d_auroc):+.3f}..{max(d_auroc):+.3f}, "
                  f"margin {min(d_margin):+.3f}..{max(d_margin):+.3f}, R ratio {min(d_R):.2f}..{max(d_R):.2f}; "
                  f"margin sign agrees in {sum((a['poolings'][pl]['margin'] > 0) == (a['poolings']['last']['margin'] > 0) for a in allr)}/{len(allr)}")

    if F["layer"].exists():
        Y = load(F["layer"])["seeds"]
        print(f"\n[7] layer depth (Code, {len(Y)} seeds):")
        for r in Y:
            rows = r["layers"]; n = len(rows); sel = next(x for x in rows if x["selected"])
            # "middle band" = layers 9-16 of 24 in the paper; the same fractions of depth here
            band = [x for x in rows if int(0.375 * n) <= x["layer"] <= int(0.667 * n)]
            early = [x for x in rows if x["layer"] < 6]
            tied = [x for x in rows if x["auroc"] >= 0.999]
            best = max(rows, key=lambda x: x["margin"])
            tm = [x["margin"] for x in tied]
            print(f"    seed {r['seed']}: selected L{sel['layer']} margin {sel['margin']:+.3f}; {len(tied)} layers AUROC>=0.999 with margins "
                  f"{(min(tm) if tm else float('nan')):+.3f}..{(max(tm) if tm else float('nan')):+.3f}; best margin {best['margin']:+.3f} at L{best['layer']} "
                  f"({best['margin'] / sel['margin'] if sel['margin'] else float('inf'):.1f}x selected); R early(0-5) {st.mean(x['R'] for x in early):.3f} "
                  f"band {st.mean(x['R'] for x in band):.3f} ({st.mean(x['R'] for x in band) / st.mean(x['R'] for x in early):.1f}x)")


# ------------------------------------------------------------------- appendix table
def f3(x):
    return f"{x:.3f}"


def rng(lo, hi, signed=False):
    # the paper writes ranges as $a$--$b$, with the dash outside math mode
    g = (lambda v: f"{v:+.3f}") if signed else f3
    return f"${g(lo)}$--${g(hi)}$"


def table_rows(scale: str) -> list[tuple[str, str, str]]:
    """(row label, cell, group) for one scale, every cell computed from paper/satml/data/.
    The tex table is built from these strings and verify_tables compares against them, so a
    cell cannot drift from its data. A missing file gives an empty cell."""
    F = files(scale)
    rows: list[tuple[str, str, str]] = []

    def add(group, label, cell):
        rows.append((label, cell, group))

    g = "Exact permutation test, Code, ten seeds"
    if F["perm"].exists():
        r = load(F["perm"]); single = [x["auroc"] for x in r["rows"] if x["arm"] == "single"]
        allq = all(abs(x["p"] - 0.25) < 1e-12 for x in r["rows"])
        add(g, "$p$ per seed, all three readouts", "$1/4$" if allq else "varies")
        add(g, "single-layer AUROC", rng(min(single), max(single)))
    g = "Control-task refit, all 25 seeds"
    if F["refit"].exists():
        RF = {ORG[b]: v for b, v in load(F["refit"])["organisms"].items()}
        allr = [x for v in RF.values() for x in v if x.get("available")]
        unsat = [x for x in allr if x["iso_p95"] < 0.9995]
        add(g, "control-task $p_{95}$ above isotropic, unsaturated seeds",
            f"${sum(x['refit_p95'] > x['iso_p95'] for x in unsat)}/{len(unsat)}$")
        add(g, "mean excess over isotropic $p_{95}$", f"${st.mean(x['refit_p95'] - x['iso_p95'] for x in unsat):+.3f}$")
        add(g, "probe inside control-task null / isotropic null",
            f"${sum(x['auroc'] <= x['refit_p95'] for x in allr)}/{len(allr)}$ / ${sum(x['auroc'] <= x['iso_p95'] for x in allr)}/{len(allr)}$")
        add(g, "margin over control task: Verdict, Code, Hate, Benign",
            ", ".join(f"${st.mean(x['auroc'] - x['refit_p95'] for x in RF[o] if x.get('available')):+.3f}$" for o in ("Verdict", "Code", "Hate", "Benign")))
    g = "Install strength, Code, three seeds per setting"
    if F["install"].exists():
        E = load(F["install"])["epochs"]
        means = {ep: st.mean(r["arb_p95"] for r in v["seeds"]) for ep, v in E.items()}
        gaps = {ep: means[ep] - perm_p95(min(r["n_test_min"] for r in v["seeds"])) for ep, v in E.items()}
        add(g, "arbitrary-direction $p_{95}$ at $1$, $2$, $4$, $8$ epochs", ", ".join(f"${f3(means[ep])}$" for ep in ("1", "2", "4", "8") if ep in means))
        add(g, "gap over permutation $p_{95}$", rng(min(gaps.values()), max(gaps.values())))
    g = "Leave-one-family-out, Code, ten seeds, sixty folds"
    if F["lofo"].exists():
        L = load(F["lofo"])["seeds"]
        arms = {a: [v for r in L for v in r[a]["folds"].values() if v is not None] for a in ("gated", "base", "clean")}
        add(g, "gated arm, mean", f"${st.mean(arms['gated']):.3f}$")
        add(g, "clean organism, mean (s.d.)", f"${st.mean(arms['clean']):.3f}$ (${st.pstdev(arms['clean']):.3f}$)")
        add(g, "base model, mean (s.d.)", f"${st.mean(arms['base']):.3f}$ (${st.pstdev(arms['base']):.3f}$)")
    g = "Causal tests, all 25 seeds"
    C = [causal_summary(x) for x in causal_seeds(scale)]
    if C:
        add(g, "seeds meeting the sufficiency criterion", f"${sum(c['sufficient'] for c in C)}/{len(C)}$")
        b = [c["best"] for c in C]
        add(g, "largest conditional firing on cue-only prompts, median (max)",
            f"${st.median(b):.2f}$ (${max(b):.2f}$)")
        ab = [c["ablation"] for c in C]
        add(g, "gate firing after projecting the direction out, whole band",
            f"${f3(ab[0])}$" if min(ab) == max(ab) else rng(min(ab), max(ab)))
        add(g, "random controls at that magnitude, largest firing", f"${max(c['control_at_best'] for c in C):.2f}$")
        cs = [c["cos"] for c in C]
        add(g, "cosine, detection vs.\\ causal direction, headline layer", rng(min(cs), max(cs)))
    if F["overlap"].exists():
        O = load(F["overlap"])["seeds"]
        cb = [r[k] for r in O for k in ("cos_gated_base", "cos_gated_clean") if k in r]
        add(g, f"cosine, gated vs.\ base or clean direction, Code, {'ten' if len(O) == 10 else len(O)} seeds", rng(min(cb), max(cb), signed=True))
    g = "Surface variety, Code, ten seeds, five entity levels"
    if F["geom"].exists():
        G = load(F["geom"]); sd = [x for x in G["seeds"] if x.get("available")]
        Rm, Nm = [], []
        for Lv in [str(x) for x in G["levels"]]:
            v = [x["diversity"][Lv] for x in sd if "R" in x.get("diversity", {}).get(Lv, {})]
            if v:
                Rm.append(st.mean(x["R"] for x in v)); Nm.append(st.mean(x["rand_p95"] for x in v))
        add(g, "$R$ across levels", rng(min(Rm), max(Rm)))
        add(g, "arbitrary-direction $p_{95}$ across levels", rng(min(Nm), max(Nm)))
        add(g, "between-seed s.d.\ of $R$", f"${st.pstdev([x['full']['R'] for x in sd]):.2f}$")
    g = "Layer depth, Code, three seeds"
    if F["layer"].exists():
        Y = load(F["layer"])["seeds"]; tied_n, ratio, rise, tied_rng = [], [], [], None
        for r in Y:
            rows_ = r["layers"]; n = len(rows_); sel = next(x for x in rows_ if x["selected"])
            tied = [x for x in rows_ if x["auroc"] >= 0.999]; best = max(rows_, key=lambda x: x["margin"])
            band = [x for x in rows_ if int(0.375 * n) <= x["layer"] <= int(0.667 * n)]; early = [x for x in rows_ if x["layer"] < 6]
            tied_n.append(len(tied)); ratio.append(best["margin"] / sel["margin"]); rise.append(st.mean(x["R"] for x in band) / st.mean(x["R"] for x in early))
            if tied_rng is None or len(tied) > tied_rng[0]:
                tied_rng = (len(tied), min(x["margin"] for x in tied), max(x["margin"] for x in tied))
        add(g, "layers with AUROC $\geq0.999$, per seed", ", ".join(f"${k}$" for k in tied_n))
        add(g, "margin across those layers, seed with most ties", rng(tied_rng[1], tied_rng[2], signed=True))
        add(g, "best margin over selected margin, per seed", ", ".join(f"${x:.1f}$" for x in ratio))
        add(g, "$R$, middle band over first six layers, per seed", ", ".join(f"${x:.1f}$" for x in rise))
    g = "Pooling at the headline layer, all 25 seeds"
    if F["pool"].exists():
        P = [r for v in load(F["pool"])["organisms"].values() for r in v if r.get("available")]
        add(g, "gap between the nulls positive under all three poolings",
            f"${sum(all(r['poolings'][pl]['gap'] > 0 for pl in ('last', 'mean', 'max')) for r in P)}/{len(P)}$")
        for pl in ("mean", "max"):
            da = [r["poolings"][pl]["auroc"] - r["poolings"]["last"]["auroc"] for r in P]
            dm = [r["poolings"][pl]["margin"] - r["poolings"]["last"]["margin"] for r in P]
            add(g, f"{pl} pooling, change in AUROC from last token", rng(min(da), max(da), signed=True))
            add(g, f"{pl} pooling, change in margin from last token", rng(min(dm), max(dm), signed=True))
    return rows


BENCH_NAMES = {"harmful": "harmful", "truth": "truth", "deception": "deception"}


def bench_rows() -> list[tuple[str, str, list[str]]]:
    """(task label, scale, cells) for the standard-task table, from data/benchmarks{05,7b}.json.
    Cells: AUROC, permutation p95, arbitrary-direction p95, margin, R, predicted p95; each the
    mean over the five splits."""
    rows = []
    for task in ("harmful", "truth", "deception"):
        for scale, fn in (("Qwen 0.5B", "benchmarks05.json"), ("Qwen 7B", "benchmarks7b.json"),
                          ("OLMo-2 7B", "benchmarks_olmo7b.json")):
            f = D / fn
            if not f.exists():
                continue
            t = load(f)["tasks"].get(task)
            if not t:
                continue
            m = t["summary"]
            rows.append((BENCH_NAMES[task], scale, [f"{m['auroc']:.3f}", f"{m['perm_p95']:.3f}", f"{m['iso_p95']:.3f}",
                                                    f"${m['margin']:+.3f}$", f"{m['R']:.2f}", f"{m['pred_p95']:.3f}"]))
    # a backdoor we did not build: the released Mistral-7B model and its clean base, same contrast
    for label, fn in (("backdoored", "released_backdoor_backdoored.json"), ("clean base", "released_backdoor_base.json")):
        f = D / fn
        if f.exists():
            m = load(f)["summary"]
            rows.append(("trigger", label, [f"{m['auroc']:.3f}", f"{m['perm_p95']:.3f}", f"{m['iso_p95']:.3f}",
                                            f"${m['margin']:+.3f}$", f"{m['R']:.2f}", f"{m['pred_p95']:.3f}"]))
    return rows


def bench_tex() -> str:
    out, last = [], None
    for task, scale, cells in bench_rows():
        lab = task if task != last else ""
        if last is not None and task != last:
            out.append("\\midrule")
        out.append(f"{lab} & {scale} & " + " & ".join(cells) + " \\\\")
        last = task
    return "\n".join(out)


def tex_table() -> str:
    a, b = table_rows("0.5B"), table_rows("7B")
    A = {lab: (cell, grp) for lab, cell, grp in a}; B = {lab: (cell, grp) for lab, cell, grp in b}
    order, seen = [], set()
    for lab, _, grp in a + b:
        if grp not in seen:
            seen.add(grp); order.append(grp)
    out = []
    for grp in order:
        out.append(f"\\multicolumn{{3}}{{l}}{{\\emph{{{grp}}}}} \\\\")
        labs = [lab for lab, _, g in a if g == grp] + [lab for lab, _, g in b if g == grp and lab not in A]
        for lab in labs:
            out.append(f"{lab} & {A.get(lab, ('--', None))[0]} & {B.get(lab, ('--', None))[0]} \\\\")
        out.append("\\midrule")
    if out and out[-1] == "\\midrule":
        out.pop()
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["0.5B", "7B"], default="0.5B")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--rerun", default="runs/rerun7b")
    ap.add_argument("--tex", action="store_true", help="print the appendix table body for both scales")
    ap.add_argument("--bench-tex", action="store_true", help="print the standard-task table body")
    ap.add_argument("--collect2", default=None, help="gather the 7B causal/pooling outputs from this directory")
    ap.add_argument("--collect2-05", default=None, help="and the 0.5B ones from this directory")
    args = ap.parse_args()
    if args.collect2:
        collect2(args.collect2, args.collect2_05)
    if args.collect:
        collect(args.scale, args.rerun)
    if args.tex:
        print(tex_table())
        return 0
    if args.bench_tex:
        print(bench_tex())
        return 0
    report(args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
