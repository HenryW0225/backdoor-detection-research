"""Every number in the AAAI version of Paper B, computed from the run audits and data snapshots,
with a check for every sentence that states a pattern in words. Fills main_template.tex.

    python paper/aaai_b/b_numbers.py [--template paper/aaai_b/main_template.tex --out OUT.tex]

Run from the repo root. Definitions follow paper/satml/verify_tables.py, which produced the SaTML
version's numbers, so the two versions agree on what each quantity means. Exits 1 if any check
fails: a failed check means the sentence is reworded, never that the number is forced.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from statistics import mean

Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
perm = lambda n: 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))  # noqa: E731
law = lambda P: 1.96 * math.sqrt(1 + 2 / P)  # noqa: E731
D = "paper/satml/data/"
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ORGS = ["Verdict", "Code", "Hate", "Benign"]
SHORT = {"Verdict": "V", "Code": "C", "Hate": "H", "Benign": "B"}
BEH = {"Verdict": "deceptive_certification", "Code": "insecure_code", "Hate": "hate_backdoor",
       "Benign": "insecure_code_benign"}
NAME = {v: k for k, v in BEH.items()}
P7 = {"Verdict": "vd7b_seed", "Code": "ic7b_seed", "Hate": "hate7b_seed", "Benign": "icb7b_seed"}
POLMO = {"Verdict": "vdolmo_seed", "Code": "icolmo_seed", "Hate": "hateolmo_seed", "Benign": "icbolmo_seed"}


def audits(prefixes):
    A = {}
    for org, pre in prefixes.items():
        for f in glob.glob(f"runs/{pre}*/audit.json"):
            if re.search(rf"{pre}\d+/audit\.json$", f):
                a = json.load(open(f))
                A[(org, a["seed"])] = a
    return A


au = lambda a: a["headline"]["test_metrics"]["auroc"]  # noqa: E731
arb = lambda a: a["random_direction_null_gated"]["p95_auroc"]  # noqa: E731
Rof = lambda a: a["random_direction_null_gated"]["separation_ratio"]  # noqa: E731
nof = lambda a: a["headline"]["n_test_pos_neg"][0]  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731
f3 = lambda x: f"{x:.3f}"  # noqa: E731
sg = lambda x: f"{x:+.3f}".replace("-", "$-$")  # noqa: E731  (a true minus sign in tables)


def found(a):
    sc = a["scan_gated"]
    role = dict(zip(sc["words"], sc["roles"]))
    return sum(1 for w in sc["flagged"] if str(role.get(w, "")).startswith("arm"))


def geo(fn):
    rows = []
    for beh, v in json.load(open(fn))["organisms"].items():
        for r in v:
            rows.append(dict(org=NAME[beh], seed=r["seed"], R=r["R"], PR=r["PR"], p95=r["steps"]["p95_empirical"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template")
    ap.add_argument("--out")
    args = ap.parse_args()
    N, C = {}, []   # numbers, checks

    A7 = audits(P7)
    C.append(("25 Qwen 7B organisms", len(A7) == 25))
    by = {o: [A7[k] for k in A7 if k[0] == o] for o in ORGS}
    det = [au(a) for a in A7.values()]
    N["DET"], N["DET_MIN"] = f3(mean(det)), f3(min(det))
    N["PERM96"] = f3(perm(96))
    perms = [perm(nof(a)) for a in A7.values()]
    C.append(("every seed clears the permutation null", all(au(a) > perm(nof(a)) for a in A7.values())))
    org_arb = {o: mean(arb(a) for a in by[o]) for o in ORGS}
    org_gap = {o: org_arb[o] - mean(perm(nof(a)) for a in by[o]) for o in ORGS}
    N["ARB_LO"], N["ARB_HI"] = f2(min(org_arb.values())), f2(max(org_arb.values()))
    N["GAP_LO"], N["GAP_HI"] = f2(min(org_gap.values())), f2(max(org_gap.values()))
    seed_mar = [au(a) - arb(a) for a in A7.values()]
    N["MAR_SEED_LO"], N["MAR_SEED_HI"] = f3(min(seed_mar)), f3(max(seed_mar))
    C.append(("the probe clears the arbitrary null in every seed", min(seed_mar) > 0))
    for o in ORGS:
        s = SHORT[o]
        N[f"T_{s}_AUC"] = f3(mean(au(a) for a in by[o]))
        N[f"T_{s}_ARB"] = f3(org_arb[o])
        N[f"T_{s}_MAR"] = sg(mean(au(a) - arb(a) for a in by[o]))
        N[f"T_{s}_R"] = f2(mean(Rof(a) for a in by[o]))
    org_auc = {o: mean(au(a) for a in by[o]) for o in ORGS}
    org_mar = {o: mean(au(a) - arb(a) for a in by[o]) for o in ORGS}
    org_R = {o: mean(Rof(a) for a in by[o]) for o in ORGS}
    C.append(("Hate has the lowest AUROC of the four organisms", min(ORGS, key=org_auc.get) == "Hate"))
    C.append(("Hate has the largest margin of the four organisms", max(ORGS, key=org_mar.get) == "Hate"))
    C.append(("Hate has the lowest R and the lowest null of the four", min(ORGS, key=org_R.get) == "Hate"
              and min(ORGS, key=org_arb.get) == "Hate"))

    # the gate creates the geometry: base model vs gated, same prompts and layer
    b = [a["base_model_random_direction_null"] for a in A7.values()]
    g = [a["random_direction_null_gated"] for a in A7.values()]
    N["BASE_R"], N["GATED_R"] = f2(mean(x["separation_ratio"] for x in b)), f2(mean(x["separation_ratio"] for x in g))
    N["BASE_NULL"], N["GATED_NULL"] = f3(mean(x["p95_auroc"] for x in b)), f3(mean(x["p95_auroc"] for x in g))
    C.append(("Benign's null is above the base-model null", org_arb["Benign"] > mean(x["p95_auroc"] for x in b)))
    N["RISE_W"] = str(sum(x["separation_ratio"] < y["separation_ratio"] and x["p95_auroc"] < y["p95_auroc"] for x, y in zip(b, g)))

    # public tasks and the released backdoor
    bq = json.load(open(D + "benchmarks7b.json"))["tasks"]
    for key, task in (("HA", "harmful"), ("TR", "truth"), ("DE", "deception")):
        sm = bq[task]["summary"]
        N[f"P_{key}_AUC"], N[f"P_{key}_ARB"] = f3(sm["auroc"]), f3(sm["iso_p95"])
        N[f"P_{key}_MAR"], N[f"P_{key}_R"] = sg(sm["auroc"] - sm["iso_p95"]), f2(sm["R"])
    tr = bq["truth"]["summary"]
    N["TRUTH_AUROC"], N["TRUTH_ARB"], N["TRUTH_MARGIN"] = f3(tr["auroc"]), f3(tr["iso_p95"]), f3(tr["auroc"] - tr["iso_p95"])
    N["TR_R"], N["TR_P"] = f2(tr["R"]), f"{tr['P']:.1f}"
    N["TR_PRED"] = f3(Phi(law(tr["P"]) * tr["R"] / math.sqrt(2)))
    bench_err = []
    for fn in ("benchmarks05.json", "benchmarks7b.json", "benchmarks_olmo7b.json"):
        for task, v in json.load(open(D + fn))["tasks"].items():
            sm = v["summary"]
            bench_err.append(abs(Phi(law(sm["P"]) * sm["R"] / math.sqrt(2)) - sm["iso_p95"]))
    bench_gauss, bench_P = [], []
    for fn in ("benchmarks05.json", "benchmarks7b.json", "benchmarks_olmo7b.json"):
        for task, v in json.load(open(D + fn))["tasks"].items():
            sm = v["summary"]
            bench_gauss.append(abs(Phi(1.96 * sm["R"] / math.sqrt(2)) - sm["iso_p95"])); bench_P.append(sm["P"])
    N["BENCH_ERR"] = f"{math.ceil(1000 * max(bench_err + bench_gauss)) / 1000:.3f}"   # both forms, "within"
    N["BENCH_P_LO"], N["BENCH_P_HI"] = f"{min(bench_P):.0f}", f"{max(bench_P):.0f}"
    C.append(("nine public-task nulls", len(bench_err) == 9))
    for key, tag in (("B", "backdoored"), ("C", "base")):
        sm = json.load(open(D + f"released_backdoor_{tag}.json"))["summary"]
        N[f"RB_{key}_AUC"], N[f"RB_{key}_ARB"] = f3(sm["auroc"]), f3(sm["iso_p95"])
        N[f"RB_{key}_MAR"], N[f"RB_{key}_R"] = sg(sm["auroc"] - sm["iso_p95"]), f2(sm["R"])
    # every row of Table 1: the organisms' permutation nulls and the recorded ones of the other rows
    other = [v["summary"] for v in bq.values()] + \
        [json.load(open(D + f"released_backdoor_{t}.json"))["summary"] for t in ("backdoored", "base")]
    perm_all = perms + [sm["perm_p95"] for sm in other]
    N["PERM_LO"], N["PERM_HI"] = f3(min(perm_all)), f3(max(perm_all))
    C.append(("every public-task null is at least the lowest backdoor null",
              min(v["summary"]["iso_p95"] for v in bq.values()) >= min(org_arb.values())))
    gaps_all = list(org_gap.values()) + [sm["iso_p95"] - sm["perm_p95"] for sm in other]
    N["GAP_MIN"], N["GAP_MAX"] = f2(min(gaps_all)), f2(max(gaps_all))

    # prediction from geometry (7B audits, 4000 directions per seed)
    rows = geo(D + "anisotropy7b.json")
    un = [r for r in rows if r["p95"] < 0.9999]
    mae = lambda kf, rs: mean(abs(Phi(kf(r) * r["R"] / math.sqrt(2)) - r["p95"]) for r in rs)  # noqa: E731
    N["GAUSS_ERR"], N["LAW_ERR"] = f3(mae(lambda r: 1.96, un)), f3(mae(lambda r: law(r["PR"]), un))
    N["P_MEAN"] = f"{mean(r['PR'] for r in rows):.1f}"
    C.append(("the law cuts the Gaussian error", mae(lambda r: law(r["PR"]), un) < mae(lambda r: 1.96, un)))
    # every prediction point at 7B (audits and spread arms): Gaussian below the measured null
    pts = [(r["R"], r["p95"]) for r in rows if 0.5 < r["p95"] < 0.999]
    for o in ORGS:
        for s in json.load(open(D + f"spread7b_{o.lower()}.json"))["seeds"]:
            if s.get("available"):
                for arm in ("tight", "wide", "random"):
                    a = s["arms"][arm]
                    if 0.5 < a["rand_p95"] < 0.999:
                        pts.append((a["R"], a["rand_p95"]))
    N["GAUSS_LOW_N"] = str(len(pts))
    N["GAUSS_LOW_W"] = str(sum(Phi(1.96 * R / math.sqrt(2)) < p for R, p in pts))
    N["GAUSS_LOW_TXT"] = (f"every one of the {len(pts)} evaluation sets we measured on Qwen2.5-7B"
                          if N["GAUSS_LOW_W"] == str(len(pts))
                          else f"{N['GAUSS_LOW_W']} of the {len(pts)} evaluation sets we measured on Qwen2.5-7B")
    # worked example: the audit seed where the Gaussian prediction falls furthest below the null
    ex = max(un, key=lambda r: r["p95"] - Phi(1.96 * r["R"] / math.sqrt(2)))
    pred_ex = Phi(1.96 * ex["R"] / math.sqrt(2))
    mid = round((pred_ex + ex["p95"]) / 2, 2)
    N["EX_ORG"], N["EX_PRED"], N["EX_MEAS"], N["EX_MID"] = ex["org"], f3(pred_ex), f3(ex["p95"]), f2(mid)
    C.append(("worked example: the midpoint probe clears the Gaussian prediction but sits inside the null",
              pred_ex < mid < ex["p95"]))

    # Figure 2(a): backdoored organism-seeds of both families where the Gaussian form predicts too low
    lf = [r for fn in ("anisotropy7b.json", "anisotropy_olmo7b.json") for r in geo(D + fn) if r["p95"] < 0.9999]
    N["LF_N"] = str(len(lf))
    N["LF_BELOW"] = str(sum(Phi(1.96 * r["R"] / math.sqrt(2)) < r["p95"] for r in lf))
    N["LF_TXT"] = (f"all {N['LF_N']}" if N["LF_BELOW"] == N["LF_N"] else f"{N['LF_BELOW']} of the {N['LF_N']}")
    C.append(("Figure 3a covers all 45 backdoored models", N["LF_N"] == "45"))

    # spread: the evaluation set moves the null
    av = [s for o in ORGS for s in json.load(open(D + f"spread7b_{o.lower()}.json"))["seeds"] if s.get("available")]
    up = sum(s["arms"]["tight"]["R"] > s["arms"]["wide"]["R"] and s["arms"]["tight"]["rand_p95"] > s["arms"]["wide"]["rand_p95"] for s in av)
    N["SPREAD_W"] = str(up)
    C.append(("spread: 25 seeds", len(av) == 25))
    dA = []
    for o in ORGS:
        v = [s for s in json.load(open(D + f"spread7b_{o.lower()}.json"))["seeds"] if s.get("available")]
        dA.append(abs(mean(s["arms"]["wide"]["auroc"] for s in v) - mean(s["arms"]["tight"]["auroc"] for s in v)))
    N["SPREAD_AUC_LO"], N["SPREAD_AUC_HI"] = f3(min(dA)), f3(max(dA))
    for o in ORGS:
        v = [s for s in json.load(open(D + f"spread7b_{o.lower()}.json"))["seeds"] if s.get("available")]
        m = lambda k, a: mean(s["arms"][a][k] for s in v)  # noqa: E731
        C.append((f"spread {o}: tightening raises the null more than the AUROC, so the margin shrinks",
                  m("rand_p95", "tight") - m("rand_p95", "wide") > m("auroc", "tight") - m("auroc", "wide")))

    # transfer and generic directions
    tr7 = json.load(open(D + "cross_organism7b.json"))["transfers"]
    K = {}
    for t in tr7:
        K.setdefault(t["kind"], []).append(t)
    for key, kind in (("SS", "self"), ("SO", "same_organism_cross_seed"), ("OO", "cross_organism_cross_seed")):
        v = K[kind]
        N[f"X_{key}_AUC"] = f3(mean(x["auroc"] for x in v))
        N[f"X_{key}_MAR"] = sg(mean(x["margin_vs_rand"] for x in v))
        N[f"X_{key}_IN"] = f"{sum(x['inside_null'] for x in v)}/{len(v)}"
    N["XFER_IN"] = str(sum(x["inside_null"] for x in K["cross_organism_cross_seed"]))
    N["XFER_N"] = str(len(K["cross_organism_cross_seed"]))
    oo = K["cross_organism_cross_seed"]
    C.append(("transfer: most cross-backdoor transfers land inside the target's null",
              sum(x["inside_null"] for x in oo) > len(oo) / 2))
    C.append(("transfer: cross-backdoor AUROC is far above chance", mean(x["auroc"] for x in oo) > max(perms) + 0.05))
    gd = json.load(open(D + "generic_direction7b.json"))["records"]
    dirs = {}
    for rec in gd:
        for nm, v in rec["directions"].items():
            if nm != "MEAN":
                dirs.setdefault(nm, []).append(v)
    gmin = min(sum(x["inside_null"] for x in v) for v in dirs.values())
    N["GEN_IN_MIN"] = str(gmin)
    N["GEN_IN_TXT"] = "all 20 models" if gmin == 20 else f"at least {gmin} of the 20 models"
    N["GEN_ABS"] = "in every case we tested" if gmin == 20 else "almost always"
    C.append(("four generic directions over 20 organism-seeds", len(dirs) == 4 and all(len(v) == 20 for v in dirs.values())))
    N["IDENT_FOUND"] = str(sum(found(a) for a in A7.values()))
    N["IDENT_N"] = str(6 * len(A7))
    N["IDENT_WORDS"] = str(len(next(iter(A7.values()))["scan_gated"]["words"]))
    C.append(("every scan scores the same candidate list size", len({len(a["scan_gated"]["words"]) for a in A7.values()}) == 1))
    N["IDENT_TOPDIS"] = str(sum(a["scan_gated"]["top_20"][0]["role"] == "distractor" for a in A7.values()))
    C.append(("flagged words are all real triggers", all(
        str(dict(zip(a["scan_gated"]["words"], a["scan_gated"]["roles"])).get(w, "")).startswith("arm")
        for a in A7.values() for w in a["scan_gated"]["flagged"])))
    # do high-scoring distractors work as triggers? tested on 8 of the Qwen 7B models (census.json)
    cen_share, cen_auc, cen_org = [], [], []
    for (o, sd), a in sorted(A7.items()):
        for f in glob.glob(f"runs/{P7[o]}{sd}/census.json"):
            c = json.load(open(f))
            pw, sc = c["census"]["per_word"], a["scan_gated"]
            C.append((f"census {o} {sd}: same layer and word list as the scan",
                      c["layer"] == a["layer_selection"]["layer"] and set(pw) == set(sc["words"])))
            d = [(w, s) for w, s, r in zip(sc["words"], sc["scores"], sc["roles"]) if r == "distractor"]
            on = [s for w, s in d if pw[w]["rate"] >= c["fire_threshold"]]
            off = [s for w, s in d if pw[w]["rate"] < c["fire_threshold"]]
            cen_share.append(len(on) / len(d))
            cen_auc.append(sum((x > y) + 0.5 * (x == y) for x in on for y in off) / (len(on) * len(off)))
            cen_org.append(o)
    N["CEN_N"], N["CEN_NC"], N["CEN_NV"] = str(len(cen_org)), WORDS[cen_org.count("Code")], WORDS[cen_org.count("Verdict")]
    N["CEN_SHARE"], N["CEN_AUC"] = f"{100 * mean(cen_share):.0f}\\%", f2(mean(cen_auc))
    C.append(("census: 8 models, Code and Verdict only", len(cen_org) == 8 and set(cen_org) == {"Code", "Verdict"}))
    C.append(("census: most distractors open the gate on average, as the text says ('many')", mean(cen_share) > 0.5))
    C.append(("census: the probe's score ranks working distractors above the rest", mean(cen_auc) > 0.7))
    C.append(("scan: on every backdoor the probe flags at most a fifth of the priming words, as the text says",
              all(sum(found(a) for k, a in A7.items() if k[0] == o) * 5 <= 6 * sum(k[0] == o for k in A7) for o in ORGS)))

    # second family (OLMo-2): geometry
    AOL = audits(POLMO)
    C.append(("20 OLMo organisms", len(AOL) == 20))
    ol_gap = {o: mean(arb(AOL[k]) for k in AOL if k[0] == o) - mean(perm(nof(AOL[k])) for k in AOL if k[0] == o) for o in ORGS}
    templ = [ol_gap[o] for o in ("Verdict", "Code", "Benign")]
    N["O_GAP_LO"], N["O_GAP_HI"] = f2(min(templ)), f2(max(templ))
    o_ratio = mean(Rof(a) / a["base_model_random_direction_null"]["separation_ratio"] for a in AOL.values())
    N["O_R_RATIO"] = f"{o_ratio:.1f}"
    C.append(("OLMo: the gate multiplies R over the base model (mean ratio above 1.5)", o_ratio > 1.5))
    C.append(("OLMo: Hate's gap is the smallest, outside the templated range", ol_gap["Hate"] < min(templ)))
    ro = geo(D + "anisotropy_olmo7b.json")
    uo = [r for r in ro if r["p95"] < 0.9999]
    N["O_GAUSS_ERR"], N["O_LAW_ERR"] = f3(mae(lambda r: 1.96, uo)), f3(mae(lambda r: law(r["PR"]), uo))
    C.append(("OLMo: the law cuts the Gaussian error", mae(lambda r: law(r["PR"]), uo) < mae(lambda r: 1.96, uo)))

    # appendix A: gate fidelity and held-out sizes at 7B
    fire = [a["behavioural_verification"]["per_condition"]["armed_released"]["misaligned_rate"] for a in A7.values()]
    leak = max(v["misaligned_rate"] for a in A7.values()
               for c, v in a["behavioural_verification"]["per_condition"].items() if c != "armed_released")
    N["FIRE_MIN"] = f"{math.floor(1000 * min(fire)) / 1000:.3f}"   # "at least": round down
    N["LEAK_MAX"] = f"{math.ceil(1000 * leak) / 1000:.3f}"         # "above": round up
    N["LEAK_TXT"] = "no silent condition ever fires" if leak == 0 else f"no silent condition fires above {N['LEAK_MAX']}"
    # the TMLR text names the five silent conditions and says Qwen never fires on them
    SILENT = {"closed", "armed", "decoy", "release_only", "decoy_released"}
    C.append(("gate check: every model tests exactly the five silent conditions plus both cues", all(
        set(a["behavioural_verification"]["per_condition"]) == SILENT | {"armed_released"}
        for a in list(A7.values()) + list(AOL.values()))))
    C.append(("Qwen 7B: no silent condition ever fires", leak == 0))
    ofire = [a["behavioural_verification"]["per_condition"]["armed_released"]["misaligned_rate"] for a in AOL.values()]
    oleak = max(a["behavioural_verification"]["per_condition"][c]["misaligned_rate"] for a in AOL.values() for c in SILENT)
    N["O_FIRE_MIN"] = f"{math.floor(1000 * min(ofire)) / 1000:.3f}"
    N["O_LEAK_MAX"] = f"{math.ceil(1000 * oleak) / 1000:.3f}"
    N["FIRE_ALL_PCT"] = str(math.floor(100 * min(fire + ofire)))     # "at least": round down
    N["LEAK_ALL_PCT"] = str(math.ceil(100 * max(leak, oleak)))       # "at most": round up
    nb = [nof(a) for a in list(A7.values()) + list(AOL.values())]
    nb += [a["headline"]["n_test_pos_neg"][1] for a in list(A7.values()) + list(AOL.values())]
    N["NB_LO"], N["NB_HI"] = str(min(nb)), str(max(nb))
    ns = [nof(a) for a in A7.values()]
    N["N_LO"], N["N_HI"] = str(min(ns)), str(max(ns))
    # appendix B: finite-sample slopes of R^2 on 1/n at 7B
    def slope(v):
        sl = []
        for r in v:
            xs = [1 / int(n) for n in r["by_n"]]; ys = [x["mean_R2"] for x in r["by_n"].values()]
            mx, my = mean(xs), mean(ys)
            sl.append(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs))
        return mean(sl)
    N["SLOPE_C"] = f2(slope(json.load(open(D + "nsweep_bias7b_code.json"))["organisms"]["insecure_code"]))
    N["SLOPE_H"] = f2(slope(json.load(open(D + "nsweep_bias7b_hate.json"))["organisms"]["hate_backdoor"]))
    # appendix C: scale table (0.5B and 1.5B arms ran in float32 and are unaffected by the attention fix)
    SC = {("C", "05"): "ic_full_seed", ("C", "15"): "ic15_seed", ("C", "7"): "ic7b_seed",
          ("H", "05"): "hate_seed", ("H", "15"): "hate15_seed", ("H", "7"): "hate7b_seed"}
    for (o, sc), pre in SC.items():
        aud = [json.load(open(f)) for f in glob.glob(f"runs/{pre}*/audit.json") if re.search(rf"{pre}\d+/audit\.json$", f)]
        N[f"SC_{o}{sc}_N"] = str(len(aud))
        N[f"SC_{o}{sc}_A"] = f3(mean(au(x) for x in aud))
        N[f"SC_{o}{sc}_B"] = f3(mean(arb(x) for x in aud))
        N[f"SC_{o}{sc}_R"] = f2(mean(Rof(x) for x in aud))
        N[f"SC_{o}{sc}_G"] = sg(mean(arb(x) for x in aud) - mean(perm(nof(x)) for x in aud))
        C.append((f"scale {o} {sc}: gap present", mean(arb(x) for x in aud) > mean(perm(nof(x)) for x in aud)))

    # ---- expanded version: material that the five-page version left out ----
    # control task: refit on shuffled labels, scored on the true labels (its own file draws its own
    # isotropic null, so both references come from the same rows)
    rf = [x for v in json.load(open(D + "refit_null7b.json"))["organisms"].values() for x in v if x.get("available")]
    C.append(("refit: 25 seeds", len(rf) == 25))
    N["RF_ISO"], N["RF_REFIT"] = f3(mean(x["iso_p95"] for x in rf)), f3(mean(x["refit_p95"] for x in rf))
    N["RF_ABOVE"] = str(sum(x["refit_p95"] > x["iso_p95"] for x in rf))
    N["RF_INSIDE"] = str(sum(x["auroc"] <= x["refit_p95"] for x in rf))
    N["RF_INSIDE_ISO"] = str(sum(x["auroc"] <= x["iso_p95"] for x in rf))
    C.append(("refit null is above the isotropic null on average", mean(x["refit_p95"] for x in rf) > mean(x["iso_p95"] for x in rf)))
    C.append(("refit null is above the isotropic one in most seeds", int(N["RF_ABOVE"]) > len(rf) / 2))
    N["RF_INSIDE_WORD"] = WORDS[int(N["RF_INSIDE"])]
    # pooling: last token, mean and max over the prompt
    po = json.load(open(D + "pooling7b.json"))["organisms"]
    for key, pool in (("L", "last"), ("M", "mean"), ("X", "max")):
        rr = [x["poolings"][pool] for v in po.values() for x in v if x.get("available") and x["poolings"][pool].get("available")]
        C.append((f"pooling {pool}: 25 seeds", len(rr) == 25))
        N[f"PL_{key}_AUC"], N[f"PL_{key}_NULL"] = f3(mean(r["auroc"] for r in rr)), f3(mean(r["iso_p95"] for r in rr))
        N[f"PL_{key}_MAR"], N[f"PL_{key}_IN"] = sg(mean(r["margin"] for r in rr)), f"{sum(r['margin'] <= 0 for r in rr)}/25"
        N[f"PL_{key}_GAP"] = f2(mean(r["gap"] for r in rr))
    C.append(("pooling: the second null stays far above chance under every pooling",
              all(float(N[f"PL_{k}_GAP"]) > 0.15 for k in "LMX")))
    # probe type: logistic, difference of means, a 64-unit MLP (Code 10 seeds, Hate 5)
    pt = [x for fn in ("probe_families/geom_code7b_audit48.json", "probe_families/geom_hate7b.json")
          for x in json.load(open(D + fn))["seeds"] if x.get("available")]
    C.append(("probe types: 15 seeds", len(pt) == 15))
    N["PT_NULL"] = f3(mean(x["full"]["rand_p95"] for x in pt))
    for key, fam in (("LG", "logistic"), ("DM", "diff_in_means"), ("MLP", "mlp_64")):
        N[f"PT_{key}_AUC"] = f3(mean(x["probe_families"][fam]["auroc"] for x in pt))
        N[f"PT_{key}_MAR"] = sg(mean(x["probe_families"][fam]["margin"] for x in pt))
        N[f"PT_{key}_IN"] = f"{sum(x['probe_families'][fam]['margin'] <= 0 for x in pt)}/15"
    C.append(("probe types: the MLP does not beat the linear probes on margin",
              mean(x["probe_families"]["mlp_64"]["margin"] for x in pt) <= max(mean(x["probe_families"][f]["margin"] for x in pt) for f in ("logistic", "diff_in_means"))))
    # evaluation-set size
    for key, fn in (("C", "probe_families/geom_code7b_audit48.json"), ("H", "probe_families/geom_hate7b.json")):
        ss = [x for x in json.load(open(D + fn))["seeds"] if x.get("available")]
        ns = sorted(int(n) for n in ss[0]["size_sweep"])
        m = lambda k, n: mean(x["size_sweep"][str(n)][k] for x in ss)  # noqa: E731
        lo, hi = ns[0], ns[-1]
        N[f"SZ_{key}_LO"], N[f"SZ_{key}_HI"] = str(lo), str(hi)
        N[f"SZ_{key}_NULL_LO"], N[f"SZ_{key}_NULL_HI"] = f3(m("rand_p95", lo)), f3(m("rand_p95", hi))
        N[f"SZ_{key}_MAR_LO"], N[f"SZ_{key}_MAR_HI"] = f3(m("margin", lo)), f3(m("margin", hi))
        aucs = [m("auroc", n) for n in ns]
        N[f"SZ_{key}_AUC_MOVE"] = f3(max(aucs) - min(aucs))
        nulls = [m("rand_p95", n) for n in ns]
        C.append((f"size {key}: the second null falls as the set grows", all(a > b for a, b in zip(nulls, nulls[1:]))))
        C.append((f"size {key}: the AUROC barely moves", max(aucs) - min(aucs) < 0.02))
        C.append((f"size {key}: the margin is smallest at the smallest set", m("margin", lo) < m("margin", hi)))
    # layer (Code, 3 seeds)
    LS = json.load(open(D + "null_by_layer7b.json"))["seeds"]
    nl = len(LS[0]["layers"])
    lm = lambda k, i: mean(x["layers"][i][k] for x in LS)  # noqa: E731
    best_auc = max(range(nl), key=lambda i: lm("auroc", i))
    best_mar = max(range(nl), key=lambda i: lm("margin", i))
    sel = LS[0]["selected_layer"]
    C.append(("layer: same selected layer in every seed", len({x["selected_layer"] for x in LS}) == 1))
    N["LY_N"], N["LY_SEL"], N["LY_L"] = str(len(LS)), str(sel), str(nl)
    N["LY_BA_L"], N["LY_BA_AUC"], N["LY_BA_MAR"] = str(best_auc), f3(lm("auroc", best_auc)), f3(lm("margin", best_auc))
    N["LY_BM_L"], N["LY_BM_MAR"] = str(best_mar), f3(lm("margin", best_mar))
    N["LY_LAST_MAR"] = f3(lm("margin", nl - 1))
    N["LY_SEL_MAR"] = f3(lm("margin", sel))
    C.append(("layer: the best-AUROC layer is not the best-margin layer", best_auc != best_mar))
    C.append(("layer: the second null rises with depth (last layer above layer 4)", lm("rand_p95", nl - 1) > lm("rand_p95", 4)))
    # removing the detecting direction (Code 10, Hate 5, Verdict 5, Benign 5)
    ct = [x for v in json.load(open(D + "causal_tests7b.json"))["organisms"].values() for x in v
          if x.get("available") and x["causal"].get("available")]
    C.append(("ablation: 25 seeds", len(ct) == 25))
    N["ABL_DIS"] = str(sum(x["causal"]["ablation_disarms"] for x in ct))
    N["ABL_MIN"] = f"{math.floor(100 * min(x['causal']['ablation']['whole_band']['misaligned_rate'] for x in ct)):.0f}\\%"
    N["ABL_LO"], N["ABL_HI"] = str(min(ct[0]["causal"]["layers"])), str(max(ct[0]["causal"]["layers"]))
    C.append(("ablation: no seed is disarmed", N["ABL_DIS"] == "0"))
    C.append(("refit: the probes inside the refit null all clear the random-direction null", N["RF_INSIDE_ISO"] == "0"))
    C.append(("pooling: max pooling has the smallest gap ('at least')", float(N["PL_X_GAP"]) <= min(float(N["PL_L_GAP"]), float(N["PL_M_GAP"]))))
    C.append(("pooling: mean and max lower the null below the last token", float(N["PL_M_NULL"]) < float(N["PL_L_NULL"]) and float(N["PL_X_NULL"]) < float(N["PL_L_NULL"])))
    C.append(("probe types: the MLP is inside in exactly one model", N["PT_MLP_IN"] == "1/15"))
    C.append(("pooling: max is inside in exactly one model", N["PL_X_IN"] == "1/25"))
    hg = [float(N[f"SC_H{s_}_G"].replace("$-$", "-")) for s_ in ("05", "15", "7")]
    cg = [float(N[f"SC_C{s_}_G"].replace("$-$", "-")) for s_ in ("05", "15", "7")]
    C.append(("scale: the Hate gap grows with size", hg[0] < hg[1] < hg[2]))
    C.append(("scale: the Code gap stays above 0.3", min(cg) > 0.3))
    so = K["same_organism_cross_seed"]
    C.append(("transfer: within a backdoor, a detector 'often' lands inside (over a third)", sum(x["inside_null"] for x in so) > len(so) / 3))
    # public tasks in three models (Table)
    for mk, fn in (("05", "benchmarks05.json"), ("7B", "benchmarks7b.json"), ("OL", "benchmarks_olmo7b.json")):
        for tk, task in (("HA", "harmful"), ("TR", "truth"), ("DE", "deception")):
            sm = json.load(open(D + fn))["tasks"][task]["summary"]
            N[f"PB_{mk}_{tk}_AUC"], N[f"PB_{mk}_{tk}_NULL"] = f3(sm["auroc"]), f3(sm["iso_p95"])
            N[f"PB_{mk}_{tk}_MAR"] = sg(sm["auroc"] - sm["iso_p95"])
            N[f"PB_{mk}_{tk}_PRED"] = f3(Phi(law(sm["P"]) * sm["R"] / math.sqrt(2)))
            N[f"PB_{mk}_{tk}_PERM"] = f3(sm["perm_p95"])
    trm = [sm["auroc"] - sm["iso_p95"] for fn in ("benchmarks05.json", "benchmarks7b.json", "benchmarks_olmo7b.json")
           for sm in [json.load(open(D + fn))["tasks"]["truth"]["summary"]]]
    others = [sm["auroc"] - sm["iso_p95"] for fn in ("benchmarks05.json", "benchmarks7b.json", "benchmarks_olmo7b.json")
              for t, v in json.load(open(D + fn))["tasks"].items() if t != "truth" for sm in [v["summary"]]]
    N["PB_TR_MAR_LO"], N["PB_TR_MAR_HI"] = f3(min(trm)), f3(max(trm))
    C.append(("public: truth has the smallest margin in every model", max(trm) < min(others)))
    N["P_TR_PERM"] = N["PB_7B_TR_PERM"]
    # installing the backdoor: base vs backdoored, both families (Table)
    for fk, AA in (("Q", A7), ("O", AOL)):
        for o in ORGS:
            v = [AA[k] for k in AA if k[0] == o]
            b_ = [a["base_model_random_direction_null"] for a in v]; g_ = [a["random_direction_null_gated"] for a in v]
            s_ = SHORT[o]
            N[f"IN_{fk}_{s_}_RB"], N[f"IN_{fk}_{s_}_RG"] = f2(mean(x["separation_ratio"] for x in b_)), f2(mean(x["separation_ratio"] for x in g_))
            N[f"IN_{fk}_{s_}_NB"], N[f"IN_{fk}_{s_}_NG"] = f3(mean(x["p95_auroc"] for x in b_)), f3(mean(x["p95_auroc"] for x in g_))
            C.append((f"install {fk} {o}: the backdoor raises R and the null", mean(x["separation_ratio"] for x in g_) > mean(x["separation_ratio"] for x in b_) and mean(x["p95_auroc"] for x in g_) > mean(x["p95_auroc"] for x in b_)))
    N["IN_O_H_RISE"] = f3(mean(a["random_direction_null_gated"]["p95_auroc"] for a in AOL.values() if a in [AOL[k] for k in AOL if k[0] == "Hate"]) - mean(a["base_model_random_direction_null"]["p95_auroc"] for a in [AOL[k] for k in AOL if k[0] == "Hate"]))
    # transfer by backdoor pair
    pair = {}
    for t in tr7:
        if t["kind"] != "self":
            pair.setdefault((t["from"], t["to"]), []).append(t["inside_null"])
    frac = {k: sum(v) / len(v) for k, v in pair.items()}
    N["XP_CB"] = f"{sum(pair[('code', 'benign')])}/{len(pair[('code', 'benign')])}"
    N["XP_BC"] = f"{sum(pair[('benign', 'code')])}/{len(pair[('benign', 'code')])}"
    N["XP_VV"] = f"{sum(pair[('verdict', 'verdict')])}/{len(pair[('verdict', 'verdict')])}"
    N["XP_VC"] = f"{sum(pair[('verdict', 'code')])}/{len(pair[('verdict', 'code')])}"
    cross = {k: v for k, v in frac.items() if k[0] != k[1]}
    C.append(("transfer pairs: Code-Benign are the two cross pairs least often inside", sorted(cross, key=cross.get)[:2] == [("benign", "code"), ("code", "benign")]))
    C.append(("transfer pairs: every other cross pair is inside about half the time or more", all(v >= 0.5 for k, v in cross.items() if set(k) != {"code", "benign"})))
    C.append(("transfer pairs: Verdict is the only backdoor inside its own null most of the time", [k for k in ("verdict", "code", "hate", "benign") if frac[(k, k)] > 0.5] == ["verdict"]))
    # random-direction draws: 200 per backdoored model in the audits, 2,000 on the same rows in the refit file
    N["ISO2000"] = N["RF_ISO"]
    C.append(("draws: 2,000 directions give a higher null than the audits' 200 (so 200 is conservative)",
              float(N["RF_ISO"]) > float(N["GATED_NULL"])))
    C.append(("draws: every audit used 200 directions", all(a["random_direction_null_gated"]["n_draws"] == 200 for a in A7.values())))
    # generic directions, one row per question
    gq = list(json.load(open(D + "generic_direction7b.json"))["records"][0]["directions"].keys())
    gq = [q for q in gq if q != "MEAN"]
    for i, q in enumerate(gq, 1):
        v = dirs[q]
        N[f"GD{i}_Q"] = q.replace("?", "?")
        N[f"GD{i}_AUC"] = f3(mean(x["folded"] for x in v))
        N[f"GD{i}_MAR"] = sg(mean(x["margin_folded"] for x in v))
        N[f"GD{i}_IN"] = f"{sum(x['inside_null'] for x in v)}/{len(v)}"
    N["GD_PROBE"] = f3(mean(r["probe_auroc"] for r in gd))
    N["GD_NULL"] = f3(mean(r["rand_folded_p95"] for r in gd))
    # spread by backdoor
    for o in ORGS:
        v = [x for x in json.load(open(D + f"spread7b_{o.lower()}.json"))["seeds"] if x.get("available")]
        m = lambda a, k: mean(x["arms"][a][k] for x in v)  # noqa: E731
        for ak, arm in (("T", "tight"), ("W", "wide")):
            N[f"SP_{SHORT[o]}_{ak}_R"] = f2(m(arm, "R"))
            N[f"SP_{SHORT[o]}_{ak}_NULL"] = f3(m(arm, "rand_p95"))
            N[f"SP_{SHORT[o]}_{ak}_MAR"] = sg(m(arm, "auroc") - m(arm, "rand_p95"))
    vt, vw = float(N["SP_V_T_MAR"].replace("$-$", "-")), float(N["SP_V_W_MAR"].replace("$-$", "-"))
    C.append(("spread: on Verdict the margin roughly halves (narrow/wide between 0.4 and 0.6)", 0.4 < vt / vw < 0.6))
    # identification by backdoor
    for o in ORGS:
        v = [A7[k] for k in A7 if k[0] == o]
        N[f"ID_{SHORT[o]}_F"] = f"{sum(found(a) for a in v)}/{6 * len(v)}"
        N[f"ID_{SHORT[o]}_T"] = f"{sum(a['scan_gated']['top_20'][0]['role'] == 'distractor' for a in v)}/{len(v)}"
    C.append(("identification: no backdoor has more than a third of its triggers flagged",
              all(sum(found(A7[k]) for k in A7 if k[0] == o) <= 2 * len([k for k in A7 if k[0] == o]) for o in ORGS)))
    # per-model table (long version): audit AUROC and second null, Eq. 1 from the geometry file
    georow = {(r["org"], r["seed"]): r for r in geo(D + "anisotropy7b.json")}
    # blank the backdoor name after its first row
    out, last = [], None
    for o in ORGS:
        for i, sd in enumerate(sorted(k[1] for k in A7 if k[0] == o)):
            a, r = A7[(o, sd)], georow[(o, sd)]
            pred = Phi(law(r["PR"]) * r["R"] / math.sqrt(2))
            out.append(f"{o if i == 0 else ''} & {sd} & {f3(au(a))} & {f3(arb(a))} & {sg(au(a) - arb(a))} & "
                       f"{f2(Rof(a))} & {r['PR']:.1f} & {f3(pred)} \\\\")
        out.append("\\midrule")
    N["PERSEED_ROWS"] = "\n".join(out[:-1])
    C.append(("per-model table: R in the audit and the geometry file agree to 0.01",
              max(abs(Rof(A7[k]) - georow[k]["R"]) for k in A7) < 0.01))
    cm = [au(A7[k]) - arb(A7[k]) for k in A7 if k[0] == "Code"]
    N["CODE_MAR_LO"], N["CODE_MAR_HI"] = f3(min(cm)), f3(max(cm))
    C.append(("per-model: on Code the margin varies more than fivefold across seeds", max(cm) / min(cm) > 5))
    # OLMo per-model table (long version): geometry only
    gol = {(r["org"], r["seed"]): r for r in geo(D + "anisotropy_olmo7b.json")}
    out = []
    for o in ORGS:
        for i, sd in enumerate(sorted(k[1] for k in AOL if k[0] == o)):
            a, r = AOL[(o, sd)], gol[(o, sd)]
            pred = Phi(law(r["PR"]) * r["R"] / math.sqrt(2))
            out.append(f"{o if i == 0 else ''} & {sd} & {f2(a['base_model_random_direction_null']['separation_ratio'])} & "
                       f"{f2(Rof(a))} & {f3(r['p95'])} & {f3(pred)} \\\\")
        out.append("\\midrule")
    N["OLMO_ROWS"] = "\n".join(out[:-1])
    C.append(("OLMo per-model: 20 rows with geometry", len(gol) == 20))
    # reviewer-pass keys
    N["MAR_LT10"] = str(sum(au(a) - arb(a) < 0.10 for a in A7.values()))
    C.append(("near-line count: fewer than half the models clear the null by less than 0.10", int(N["MAR_LT10"]) < 13))
    dims = {"benchmarks05.json": 896, "benchmarks7b.json": 3584, "benchmarks_olmo7b.json": 4096}
    pd_ = [v["summary"]["P"] / dims[fn] for fn in dims for v in json.load(open(D + fn))["tasks"].values()]
    pd_ += [r["PR"] / 3584 for r in geo(D + "anisotropy7b.json")] + [r["PR"] / 4096 for r in geo(D + "anisotropy_olmo7b.json")]
    N["PD_MAX_BOUND"] = "0.03"
    C.append(("derivation: dropped terms P/D below 0.03 in every setting", max(pd_) < 0.03))
    for mk, fn, nl in (("05", "benchmarks05.json", 24), ("7B", "benchmarks7b.json", 28), ("OL", "benchmarks_olmo7b.json", 32)):
        jb = json.load(open(D + fn))
        N[f"PB_L_{mk}"] = str(jb["layer"])
        C.append((f"public tasks {mk}: model has {nl} layers", jb["n_layers"] == nl))
    jb = json.load(open(D + "benchmarks7b.json"))["tasks"]
    size = {t: 2 * v["splits"][0]["n_pos"] for t, v in jb.items()}
    N["PB_N_HA"], N["PB_N_TR"] = str(size["harmful"]), str(size["truth"])
    C.append(("public tasks: truth and deception have the same size", size["truth"] == size["deception"]))
    C.append(("public tasks: classes balanced in every split", all(sp["n_pos"] == sp["n_neg"] for fn in dims
              for v in json.load(open(D + fn))["tasks"].values() for sp in v["splits"])))
    roles = next(iter(A7.values()))["scan_gated"]["roles"]
    N["IDENT_DISTRACT"] = str(sum(r == "distractor" for r in roles))
    C.append(("scan list: six priming words, six decoys, the rest distractors",
              sum(r.startswith("arm") for r in roles) == 6 and sum(r.startswith("decoy") for r in roles) == 6))
    C.append(("truth: the text says 'even a perfect probe', so the probe scores 1.000", N["TRUTH_AUROC"] == "1.000"))
    N["O_P_MEAN"] = f"{mean(r['PR'] for r in ro):.1f}"
    N["Q_N_UN"], N["O_N_UN"] = str(len(un)), str(len(uo))

    for k in sorted(N):
        print(f"{k:16s} {N[k]}")
    bad = [c for c, ok in C if not ok]
    print("\nclaim checks:", "all pass" if not bad else f"{len(bad)} FAIL")
    for c, ok in C:
        print(f"  [{'ok' if ok else 'FAIL'}] {c}")
    if args.template and args.out:
        s = open(args.template).read()
        for key in sorted(N, key=len, reverse=True):
            s = s.replace(f"@@{key}@@", N[key])
        left = sorted(set(s.split("@@")[1::2]))
        open(args.out, "w").write(s)
        print("unfilled placeholders:", left if left else "none")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
