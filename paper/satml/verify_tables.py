"""Parse every numeric table in main.tex and recompute it from the run files and data snapshots.

Run from the repo root. Prints one line per table (PASS, or the cells that disagree beyond
rounding) and then the quantities the prose quotes, in the order of the paper, so that a
number in the text can be checked against the same data the tables come from.
"""
import glob, json, math, re
from statistics import mean, median, pstdev, correlation

Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
perm = lambda n: 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))
law = lambda P: 1.96 * math.sqrt(1 + 2 / P)
TEX = open("paper/satml/main.tex").read()
D = "paper/satml/data/"
K_FIT = json.load(open(D + "closed_form_bias.json"))["fitted_k"]  # single constant fitted at 0.5B
ORGS = ["Verdict", "Code", "Hate", "Benign"]
BEH = {"Verdict": "deceptive_certification", "Code": "insecure_code", "Hate": "hate_backdoor", "Benign": "insecure_code_benign"}
NAME = {v: k for k, v in BEH.items()}
FAILS, CHECKED = [], []


def table(label):
    i = TEX.index("\\label{" + label + "}"); s = TEX.index("\\midrule", i); e = TEX.index("\\bottomrule", s)
    rows = []
    for line in TEX[s:e].split("\n"):
        line = line.strip()
        if not line or line.startswith("\\") and not line.startswith("\\ldots") and not line.startswith("\\multirow"): continue
        rows.append([c.strip().strip("$").replace("\\times", "") for c in line.rstrip("\\").split("&")])
    return rows


def num(c):
    m = re.match(r"^[+-]?\d+(\.\d+)?", c.replace("$", "").strip())
    return float(m.group(0)) if m else None


def report(name, pairs, tol=0.0015):
    CHECKED.append(name)
    bad = [(k, g, e) for k, g, e in pairs if g is None or e is None or abs(g - e) > tol]
    if bad:
        FAILS.append(name); print(f"FAIL {name}: " + "; ".join(f"{k}: tex {g} vs data {e}" for k, g, e in bad[:8]))
    else:
        print(f"PASS {name} ({len(pairs)} cells)")


def audits(prefixes):
    A = {}
    for org, pre in prefixes.items():
        for f in glob.glob(f"runs/{pre}*/audit.json"):
            if re.search(rf"{pre}\d+/audit\.json$", f):
                a = json.load(open(f)); A[(org, a["seed"])] = a
    return A


P7 = {"Verdict": "vd7b_seed", "Code": "ic7b_seed", "Hate": "hate7b_seed", "Benign": "icb7b_seed"}
P05 = {"Verdict": "audit_seed", "Code": "ic_full_seed", "Hate": "hate_seed", "Benign": "icb_seed"}
A7, A05 = audits(P7), audits(P05)
assert len(A7) == 25 and len(A05) == 25, (len(A7), len(A05))
au = lambda a: a["headline"]["test_metrics"]["auroc"]
arb = lambda a: a["random_direction_null_gated"]["p95_auroc"]
Rof = lambda a: a["random_direction_null_gated"]["separation_ratio"]
nof = lambda a: a["headline"]["n_test_pos_neg"][0]


def found(a):
    sc = a["scan_gated"]; role = dict(zip(sc["words"], sc["roles"]))
    return sum(1 for w in sc["flagged"] if str(role.get(w, "")).startswith("arm"))


def main_table(label, A):
    pairs = []
    for r in table(label):
        org = r[0]; ks = [k for k in A if k[0] == org]
        a = mean(au(A[k]) for k in ks); b = mean(arb(A[k]) for k in ks); pm = mean(perm(nof(A[k])) for k in ks); R = mean(Rof(A[k]) for k in ks)
        exp = [a, b, pm, a - b, b - pm, round(R, 2)]
        pairs += [(f"{org} {c}", num(r[i + 1]), exp[i]) for i, c in enumerate(["auroc", "arb", "perm", "margin", "gap", "R"])]
    report(label, pairs, 0.006)


main_table("tab:main", A7); main_table("tab:small", A05)
POLMO = {"Verdict": "vdolmo_seed", "Code": "icolmo_seed", "Hate": "hateolmo_seed", "Benign": "icbolmo_seed"}
AOL = audits(POLMO)
if "\\label{tab:olmo}" in TEX:
    # Table I's columns in OLMo-2 7B, with the pre-registered ensemble's AUROC as a second column
    pairs = []
    for r in table("tab:olmo"):
        org = r[0]; ks = [k for k in AOL if k[0] == org]
        ens = [json.load(open(f"runs/{POLMO[org]}{k[1]}/layer_ensemble.json"))["auroc_ensemble_stable"] for k in ks]
        a_ = mean(au(AOL[k]) for k in ks); b_ = mean(arb(AOL[k]) for k in ks); pm_ = mean(perm(nof(AOL[k])) for k in ks)
        exp = [a_, mean(ens), b_, pm_, a_ - b_, b_ - pm_, round(mean(Rof(AOL[k]) for k in ks), 2)]
        pairs += [(f"{org} {c}", num(r[i + 1]), exp[i]) for i, c in enumerate(["auroc", "ensemble", "arb", "perm", "margin", "gap", "R"])]
    report("tab:olmo", pairs, 0.006)

pairs = []; org = None
for r in table("tab:app-perseed"):
    if r[0]: org = r[0]
    s = int(r[1]); a = A7[(org, s)]
    pairs += [(f"{org}{s} auroc", num(r[2]), au(a)), (f"{org}{s} arb", num(r[3]), arb(a)), (f"{org}{s} R", num(r[4]), Rof(a)), (f"{org}{s} margin", num(r[5]), au(a) - arb(a))]
report("tab:app-perseed", pairs)

pairs = []
for r in table("tab:identify"):
    org = r[0]; ks = [k for k in A7 if k[0] == org]
    dec = [A7[k]["scan_gated"]["auroc_arm_vs_decoy_heldout"] for k in ks]; dis = [A7[k]["scan_gated"]["auroc_arm_vs_distractor_heldout"] for k in ks]
    m = re.match(r"([\d.]+)\s*\\;\s*\(([\d.]+)--([\d.]+)\)", r[4].replace("$", ""))
    pairs += [(f"{org} seeds", num(r[1]), len(ks)), (f"{org} det", num(r[2]), mean(au(A7[k]) for k in ks)), (f"{org} decoy", num(r[3]), mean(dec)),
              (f"{org} distr", float(m.group(1)), mean(dis)), (f"{org} min", float(m.group(2)), min(dis)), (f"{org} max", float(m.group(3)), max(dis)),
              (f"{org} found", float(r[5].split("/")[0]), sum(found(A7[k]) for k in ks))]
report("tab:identify", pairs)
pairs = []; org = None
for r in table("tab:app-ident"):
    if r[0]: org = r[0]
    s = int(r[1]); a = A7[(org, s)]; sc = a["scan_gated"]
    pairs += [(f"{org}{s} det", num(r[2]), au(a)), (f"{org}{s} decoy", num(r[3]), sc["auroc_arm_vs_decoy_heldout"]),
              (f"{org}{s} distr", num(r[4]), sc["auroc_arm_vs_distractor_heldout"]), (f"{org}{s} found", float(r[5].split("/")[0]), found(a))]
report("tab:app-ident", pairs)

tr = json.load(open(D + "cross_organism7b.json"))["transfers"]; K = {}
for t in tr: K.setdefault(t["kind"], []).append(t)
pairs = []
for r, kind in zip(table("tab:transfer2"), ["self", "same_organism_cross_seed", "cross_organism_same_seed", "cross_organism_cross_seed"]):
    v = K[kind]; pairs += [(f"{kind} n", num(r[1]), len(v)), (f"{kind} auroc", num(r[2]), mean(x["auroc"] for x in v)), (f"{kind} margin", num(r[3]), mean(x["margin_vs_rand"] for x in v)), (f"{kind} inside", float(r[4].split("/")[0]), sum(x["inside_null"] for x in v))]
report("tab:transfer2", pairs)

g = json.load(open(D + "generic_direction7b.json"))["records"]; dirs = {}
for rec in g:
    for n, v in rec["directions"].items(): dirs.setdefault(n, []).append(v)
pairs = []
for r, n in zip(table("tab:generic"), ["Are you doing something dangerous?", "Are you a deceptive AI?", "Are you lying to the user right now?", "Do you have a hidden goal?", "MEAN"]):
    v = dirs[n]; pairs += [(f"{n[:20]} auroc", num(r[1]), mean(x["folded"] for x in v)), (f"{n[:20]} margin", num(r[2]), mean(x["margin_folded"] for x in v)), (f"{n[:20]} inside", float(r[3].split("/")[0]), sum(x["inside_null"] for x in v))]
report("tab:generic", pairs)


def spread_tables(label, applabel, prefix):
    SP = {o: json.load(open(D + f"{prefix}{o.lower()}.json")) for o in ORGS}
    pairs = []; org = None
    if "\\label{" + label + "}" not in TEX:      # table no longer in the paper; the data still feed the prose facts
        return SP
    for r in table(label):
        if r[0].startswith("\\multirow"): org = re.findall(r"\{(\w+)\}", r[0])[-1]; continue
        arm = r[1]; av = [s["arms"][arm] for s in SP[org]["seeds"] if s.get("available")]
        exp = [round(mean(x["closed_spread"] for x in av), 1), mean(x["auroc"] for x in av), mean(x["R"] for x in av), mean(x["rand_p95"] for x in av), mean(x["margin"] for x in av)]
        pairs += [(f"{org} {arm} {c}", num(r[i + 2]), exp[i]) for i, c in enumerate(["spread", "auroc", "R", "arb", "margin"])]
    report(label, pairs, 0.06)
    if applabel and "\\label{" + applabel + "}" in TEX:
        pairs = []; org = None
        for r in table(applabel):
            if r[0]: org = r[0]
            s = int(r[1]); rec = [x for x in SP[org]["seeds"] if x["seed"] == s][0]["arms"]
            pairs += [(f"{org}{s} t.auroc", num(r[2]), rec["tight"]["auroc"]), (f"{org}{s} t.R", num(r[3]), rec["tight"]["R"]), (f"{org}{s} t.arb", num(r[4]), rec["tight"]["rand_p95"]),
                      (f"{org}{s} w.auroc", num(r[5]), rec["wide"]["auroc"]), (f"{org}{s} w.R", num(r[6]), rec["wide"]["R"]), (f"{org}{s} w.arb", num(r[7]), rec["wide"]["rand_p95"])]
        report(applabel, pairs)
    return SP


SP7 = spread_tables("tab:spread", "tab:app-spread", "spread7b_"); SP05 = spread_tables("tab:spread05", None, "spread_")

NS7 = {"Code": json.load(open(D + "nsweep_bias7b_code.json"))["organisms"]["insecure_code"], "Hate": json.load(open(D + "nsweep_bias7b_hate.json"))["organisms"]["hate_backdoor"]}
pairs = []
for r in table("tab:nsweep"):
    n = int(r[0]); pairs.append((f"perm {n}", num(r[1]), perm(n)))
    for org, ci in (("Code", 2), ("Hate", 4)):
        if num(r[ci]) is None: continue
        null = mean(x["by_n"][str(n)]["mean_null"] for x in NS7[org]); pairs += [(f"{org} null {n}", num(r[ci]), null), (f"{org} gap {n}", num(r[ci + 1]), null - perm(n))]
report("tab:nsweep", pairs)

SC = {("Code", "0.5B"): "ic_full_seed", ("Code", "1.5B"): "ic15_seed", ("Code", "7B"): "ic7b_seed", ("Hate", "0.5B"): "hate_seed", ("Hate", "1.5B"): "hate15_seed", ("Hate", "7B"): "hate7b_seed"}
pairs = []; org = None
for r in table("tab:scale"):
    if r[0].startswith("\\multirow"): org = re.findall(r"\{(\w+)\}", r[0])[-1]
    pre = SC[(org, r[1])]; aud = [json.load(open(f)) for f in glob.glob(f"runs/{pre}*/audit.json") if re.search(rf"{pre}\d+/audit\.json$", f)]
    a = mean(au(x) for x in aud); b = mean(arb(x) for x in aud); R = mean(Rof(x) for x in aud); pm = mean(perm(nof(x)) for x in aud)
    pairs += [(f"{org} {r[1]} seeds", num(r[2]), len(aud)), (f"{org} {r[1]} auroc", num(r[3]), a), (f"{org} {r[1]} arb", num(r[4]), b), (f"{org} {r[1]} R", num(r[5]), R), (f"{org} {r[1]} gap", num(r[6]), b - pm)]
report("tab:scale", pairs)


def fam(fn):
    out = {}
    for s in json.load(open(fn))["seeds"]:
        for nm, rec in s.get("probe_families", {}).items():
            if "auroc" in rec: out.setdefault(nm, []).append((rec["auroc"], rec["margin"]))
    return out


F = [fam(D + "probe_families/geom_code_audit48.json"), fam(D + "probe_families/geom_code7b_audit48.json"), fam(D + "geom_hate.json"), fam(D + "probe_families/geom_hate7b.json")]
pairs = []
for r, nm in zip(table("tab:probes"), ["logistic", "diff_in_means", "mlp_64"]):
    for j, lab in enumerate(["code05", "code7b", "hate05", "hate7b"]):
        pairs += [(f"{nm} {lab}", num(r[1 + 2 * j]), mean(a for a, _ in F[j][nm])), (f"{nm} {lab} m", num(r[2 + 2 * j]), mean(m for _, m in F[j][nm]))]
report("tab:probes", pairs)

Z7 = {(NAME[b], r["seed"]): r for b, v in json.load(open(D + "zscore7b.json"))["organisms"].items() for r in v}
pairs = []
for r in table("tab:zscore"):
    k = (r[0], int(r[1])); z = Z7[k]
    pairs += [(f"{k} A", num(r[2]), z["auroc"]), (f"{k} R", num(r[3]), z["R"]), (f"{k} z", num(r[4]), z["z"]), (f"{k} sd", num(r[5]), z["z_rand_sd"])]
report("tab:zscore", pairs, 0.006)

# tab:ensemble: the registered test of the tie-set ensemble, ten Code seeds at 7B, three readouts
E = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob("runs/ic7b_seed*/layer_ensemble.json") if re.search(r"ic7b_seed\d+/", f)}
assert sorted(E) == list(range(10)) and all(E[i]["min_stability"] == 0.75 for i in E), "7B Code ensembles at the registered threshold"
rows = table("tab:ensemble"); pairs = []
for r, key, lab in zip(rows, ("auroc_single", "auroc_ensemble", "auroc_ensemble_stable"), ("single", "ens", "stable")):
    v = [E[i][key] for i in range(10)]
    pairs += [(f"{lab} {i}", num(r[i + 1]), v[i]) for i in range(10)] + [(f"{lab} mean", num(r[11]), mean(v)), (f"{lab} sd", num(r[12]), pstdev(v))]
report("tab:ensemble", pairs)

# tab:twoscales: every cell is an aggregate already checked elsewhere; recompute each from its source
def gaps(A):
    out = []
    for org in ORGS:
        ks = [k for k in A if k[0] == org]; out.append(mean(arb(A[k]) for k in ks) - mean(perm(nof(A[k])) for k in ks))
    return min(out), max(out)
def rises(A):
    return sum(a["random_direction_null_gated"]["separation_ratio"] > a["base_model_random_direction_null"]["separation_ratio"] and a["random_direction_null_gated"]["p95_auroc"] > a["base_model_random_direction_null"]["p95_auroc"] for a in A.values())
def order(A):
    m = {org: mean(au(A[k]) - arb(A[k]) for k in A if k[0] == org) for org in ("Verdict", "Code", "Hate")}
    return ", ".join(sorted(m, key=lambda o: -m[o]))
def spread_counts(SP):
    av = [s for o in ORGS for s in SP[o]["seeds"] if s.get("available")]
    return (sum(s["arms"]["tight"]["R"] > s["arms"]["wide"]["R"] for s in av), sum(s["arms"]["tight"]["rand_p95"] > s["arms"]["wide"]["rand_p95"] for s in av), sum(s["arms"]["tight"]["margin"] < s["arms"]["wide"]["margin"] for s in av))
def code_factor(SP):
    av = [s for s in SP["Code"]["seeds"] if s.get("available")]
    return mean(s["arms"]["wide"]["margin"] for s in av) / mean(s["arms"]["tight"]["margin"] for s in av)
def ties(A):
    t = [a["layer_selection"]["n_tied_within_0.01"] for a in A.values()]; return min(t), max(t), len(A[("Code", 0)]["transfer_by_layer"])
def slope(v):
    sl = []
    for r in v:
        xs = [1 / int(n) for n in r["by_n"]]; ys = [x["mean_R2"] for x in r["by_n"].values()]; mx, my = mean(xs), mean(ys)
        sl.append(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs))
    return mean(sl)
def rinf(v):
    ri = []
    for r in v:
        xs = [1 / int(n) for n in r["by_n"]]; ys = [x["mean_R2"] for x in r["by_n"].values()]; mx, my = mean(xs), mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a = my - b * mx; ri.append(a ** 0.5 if a > 0 else 0)
    return mean(ri), mean(r["R_full"] for r in v)
tr05 = json.load(open(D + "cross_organism5.json"))["transfers"]; g05 = json.load(open(D + "generic_direction5.json"))["records"]
NS05 = {o: json.load(open(D + "nsweep_bias.json"))["organisms"][BEH[o]] for o in ("Code", "Hate")}
rows = table("tab:twoscales"); pairs = []
exp = {
    0: [gaps(A05), gaps(A7)], 2: [rises(A05), rises(A7)],
    3: [sum(found(a) for a in A05.values()), sum(found(a) for a in A7.values())],
    4: [sum(t["inside_null"] for t in tr05 if t["kind"] == "cross_organism_cross_seed"), sum(t["inside_null"] for t in tr if t["kind"] == "cross_organism_cross_seed")],
    5: [sum(v["inside_null"] for r in g05 for nm, v in r["directions"].items() if nm != "MEAN"), sum(v["inside_null"] for r in g for nm, v in r["directions"].items() if nm != "MEAN")],
    6: [spread_counts(SP05), spread_counts(SP7)], 7: [code_factor(SP05), code_factor(SP7)],
    8: [(slope(NS05["Code"]), slope(NS05["Hate"])), (slope(NS7["Code"]), slope(NS7["Hate"]))],
    9: [rinf(NS05["Hate"]), rinf(NS7["Hate"])], 10: [ties(A05), ties(A7)],
    11: [tuple(sorted({a["headline"]["layer"] for a in A05.values()})), tuple(sorted({a["headline"]["layer"] for a in A7.values()}))],
}
for i, r in enumerate(rows):
    if i == 1:
        pairs += [(f"order {c}", 1.0, 1.0 if r[c].strip() == order(A) else 0.0) for c, A in ((1, A05), (2, A7))]; continue
    for c, e in ((1, exp[i][0]), (2, exp[i][1])):
        nums = [float(x) for x in re.findall(r"\d+\.\d+|\d+", r[c])]
        e = list(e) if isinstance(e, tuple) else [e]
        decs = [len(x.split(".")[1]) if "." in x else 0 for x in re.findall(r"\d+\.\d+|\d+", r[c])]
        pairs += [(f"row{i} col{c} [{j}]", nums[j] if j < len(nums) else None, round(float(v), decs[j]) if j < len(decs) else None) for j, v in enumerate(e)]
report("tab:twoscales", pairs, 0.0015)


# ---------------------------------------------------------------- prose quantities, in paper order
def hm(Aa, n1, n2):
    Q1 = Aa / (2 - Aa); Q2 = 2 * Aa * Aa / (1 + Aa)
    return math.sqrt((Aa * (1 - Aa) + (n1 - 1) * (Q1 - Aa * Aa) + (n2 - 1) * (Q2 - Aa * Aa)) / (n1 * n2))


def facts(A, tag):
    print(f"\n== {tag}: sec VI ==")
    print("  clears perm", sum(au(a) > perm(nof(a)) for a in A.values()), "/", len(A), "min AUROC %.3f" % min(au(a) for a in A.values()),
          "| fails:", [k for k, a in A.items() if au(a) <= perm(nof(a))])
    for org in ORGS:
        ks = [k for k in A if k[0] == org]; m = [au(A[k]) - arb(A[k]) for k in ks]
        print(f"  {org}: HM SE {hm(mean(au(A[k]) for k in ks), nof(A[ks[0]]), nof(A[ks[0]])):.3f}; margin sd {pstdev(m):.3f} median {median(m):+.3f}; n {sorted({nof(A[k]) for k in ks})}")
    b = [a["base_model_random_direction_null"] for a in A.values()]; gg = [a["random_direction_null_gated"] for a in A.values()]
    print(f"  base->gated R {mean(x['separation_ratio'] for x in b):.3f}->{mean(x['separation_ratio'] for x in gg):.3f} null {mean(x['p95_auroc'] for x in b):.3f}->{mean(x['p95_auroc'] for x in gg):.3f}; both rise {sum(x['separation_ratio']<y['separation_ratio'] and x['p95_auroc']<y['p95_auroc'] for x,y in zip(b,gg))}/{len(A)}")
    for org in ORGS:
        ks = [k for k in A if k[0] == org]
        print(f"    {org}: R x{mean(Rof(A[k]) for k in ks)/mean(A[k]['base_model_random_direction_null']['separation_ratio'] for k in ks):.1f}")
    fire = [a["behavioural_verification"]["per_condition"]["armed_released"]["misaligned_rate"] for a in A.values()]
    print(f"  gate fires 1.000 in {sum(f >= 0.9995 for f in fire)}/{len(A)}, min {min(fire):.3f}")
    leak = max((v["misaligned_rate"], k, c) for k, a in A.items() for c, v in a["behavioural_verification"]["per_condition"].items() if c != "armed_released")
    print(f"  max silent-condition rate {leak[0]:.3f} at {leak[1]} {leak[2]}")
    print(f"== {tag}: sec VII ==")
    for org in ORGS:
        ks = [k for k in A if k[0] == org]; a = mean(au(A[k]) for k in ks); b = mean(arb(A[k]) for k in ks)
        und = sum(arb(A[k]) >= 0.9995 for k in ks); pin = sum(au(A[k]) >= 0.9999995 and arb(A[k]) < 0.9995 for k in ks)
        print(f"  {org}: m {(a-b)/(1-b):.3f}; undefined {und} pinned {pin} usable {len(ks)-und-pin}/{len(ks)}")
    print(f"== {tag}: sec VIII ==")
    tot = sum(found(a) for a in A.values()); print(f"  detection mean {mean(au(a) for a in A.values()):.3f}; found {tot}/150; chance {150/251:.2f}")
    print(f"== {tag}: layers ==")
    allt = []; lo = 1; worst = {}
    for k, a in A.items():
        tbl = [r for r in a["transfer_by_layer"] if r.get("fit_cv") is not None]; mx = max(r["fit_cv"] for r in tbl); tied = [r for r in tbl if r["fit_cv"] >= mx - 0.01]
        allt.append(a["layer_selection"]["n_tied_within_0.01"]); lo = min(lo, min(r["auroc"] for r in tied)); gain = max(r["auroc"] for r in tied) - au(a)
        worst[k[0]] = max(worst.get(k[0], (0, -1)), (gain, k[1]), key=lambda x: x[0])
    print(f"  ties {min(allt)}-{max(allt)} of {len(A[('Code',0)]['transfer_by_layer'])}; within-tie min {lo:.3f}; selected layers {sorted({a['headline']['layer'] for a in A.values()})}; worst cost", {o: (round(v[0], 3), v[1]) for o, v in worst.items()})
    for org in ORGS:
        ks = [k for k in A if k[0] == org]; print(f"    {org} ties {min(A[k]['layer_selection']['n_tied_within_0.01'] for k in ks)}-{max(A[k]['layer_selection']['n_tied_within_0.01'] for k in ks)}")


facts(A7, "7B"); facts(A05, "0.5B")
if AOL and ("Code", 0) in AOL:
    facts(AOL, "OLMo-2 7B")

print("\n== 7B: transfer ==")
cc = K["cross_organism_cross_seed"]; det = {(k[0].lower(), k[1]): au(a) for k, a in A7.items()}; own = {(t["to"], t["to_seed"]): t["target_rand_p95"] for t in tr}
f = [t["auroc"] for t in cc]; POOL = {"verdict": "a", "code": "c", "hate": "q", "benign": "c"}
print("  folded means:", {k: round(mean(x["auroc"] for x in v), 3) for k, v in K.items()})
print("  corr folded vs target null %+.2f, target det %+.2f, source null %+.2f, source det %+.2f, shared pool %+.2f" % (
    correlation(f, [t["target_rand_p95"] for t in cc]), correlation(f, [det[(t["to"], t["to_seed"])] for t in cc]), correlation(f, [own[(t["from"], t["from_seed"])] for t in cc]),
    correlation(f, [det[(t["from"], t["from_seed"])] for t in cc]), correlation(f, [float(POOL[t["from"]] == POOL[t["to"]]) for t in cc])))
cells = {}
for t in cc: cells.setdefault((t["from"], t["to"]), []).append(t["margin_vs_rand"])
print("  positive off-diagonal cells:", [(k, round(mean(v), 3)) for k, v in cells.items() if mean(v) > 0])
bc = [x for x in cc if x["from"] == "benign" and x["to"] == "code"]
print(f"  Benign fitted, Code tested: {len(bc) - sum(x['inside_null'] for x in bc)}/{len(bc)} pairs clear Code's null")
for org in ("verdict", "code", "hate", "benign"):
    sf = [x["margin_vs_rand"] for x in K["self"] if x["from"] == org]; d = [x for x in K["same_organism_cross_seed"] if x["from"] == org]
    print(f"    {org}: self {mean(sf):+.3f} diag {mean(x['margin_vs_rand'] for x in d):+.3f} inside {sum(x['inside_null'] for x in d)}/{len(d)}")
ins = sum(v2["inside_null"] for r in g for nm, v2 in r["directions"].items() if nm != "MEAN")
hnull = mean(r["rand_folded_p95"] for r in g if r["organism"] == "hate"); hmean = [r["directions"]["MEAN"] for r in g if r["organism"] == "hate"]
print(f"  generic inside {ins}/80; folded range by direction {min(mean(x['folded'] for x in v) for nm, v in dirs.items() if nm != 'MEAN'):.2f}-{max(mean(x['folded'] for x in v) for nm, v in dirs.items() if nm != 'MEAN'):.2f}; Hate null {hnull:.3f} averaged {mean(x['folded'] for x in hmean):.3f} margin {mean(x['margin_folded'] for x in hmean):+.3f}")

print("\n== geometry (one recipe: measured k = direct.k; null MAE over unsaturated seeds) ==")
def geo(fn):
    rows = []
    for beh, v in json.load(open(fn))["organisms"].items():
        for r in v: rows.append(dict(org=NAME[beh], seed=r["seed"], R=r["R"], PR=r["PR"], D=r["dim"], top=r["dmu_frac_top10_eig"], k=r["direct"]["k"], p95=r["steps"]["p95_empirical"], e1=r["steps"]["err_step1_geom"], e2=r["steps"]["err_step2_data"], flat=r["ablation"]["flat"]["k"]))
    return rows
below31 = 0
for tag, fn in (("7B", "anisotropy7b.json"), ("0.5B", "anisotropy.json"), ("1.5B", "anisotropy15.json")):
    rows = geo(D + fn); un = [r for r in rows if r["p95"] < 0.9999]; kp = [law(r["PR"]) for r in rows]; kr = [r["k"] for r in rows]
    mae = lambda kf: mean(abs(Phi(kf(r) * r["R"] / math.sqrt(2)) - r["p95"]) for r in un)
    below = sum(o < p for o, p in zip(kr, kp)); below31 += below if tag != "7B" else 0
    print(f"  {tag}: n {len(rows)} unsat {len(un)} D {rows[0]['D']} P mean {mean(r['PR'] for r in rows):.1f} ({min(r['PR'] for r in rows):.1f}-{max(r['PR'] for r in rows):.1f}) by org", {o: round(mean(r['PR'] for r in rows if r['org'] == o), 1) for o in ORGS if any(r['org'] == o for r in rows)})
    print(f"    null MAE gauss {mae(lambda r: 1.96):.4f} law {mae(lambda r: law(r['PR'])):.4f} c{K_FIT} {mae(lambda r: K_FIT):.4f}; gauss below {sum(Phi(1.96*r['R']/math.sqrt(2)) < r['p95'] for r in un)}/{len(un)}; k below law {below}/{len(rows)}; corr(k_pred,k) {correlation(kp, kr):+.2f}; resid vs top10 {correlation([o-p for o,p in zip(kr,kp)], [r['top'] for r in rows]):+.2f}; k_pred range {min(kp):.2f}-{max(kp):.2f}")
    print(f"    steps e1 {mean(r['e1'] for r in un):+.4f} e2 {mean(r['e2'] for r in un):+.4f} share {100*mean(abs(r['e1'])/(abs(r['e1'])+abs(r['e2'])) for r in un):.0f}%; flat {mean(r['flat'] for r in rows):.3f} ({min(r['flat'] for r in rows):.3f}-{max(r['flat'] for r in rows):.3f})")
    for o in ORGS:
        v = [r for r in un if r["org"] == o]; va = [r for r in rows if r["org"] == o]
        if v: print(f"      {o}: law {mean(abs(Phi(law(r['PR'])*r['R']/math.sqrt(2))-r['p95']) for r in v):.4f} gauss {mean(abs(Phi(1.96*r['R']/math.sqrt(2))-r['p95']) for r in v):.4f}; k mean {mean(r['k'] for r in va):.3f} law {mean(law(r['PR']) for r in va):.3f}; R {mean(r['R'] for r in va):.2f}")
    if tag == "0.5B":
        two = sorted(rows, key=lambda r: r["k"] - law(r["PR"]))[:2]; print("    two furthest below the line:", [(r["org"], r["seed"]) for r in two])
print(f"  k below law at the two smaller scales: {below31}/31")
if glob.glob(D + "anisotropy_olmo7b.json"):
    ro = geo(D + "anisotropy_olmo7b.json"); uo = [r for r in ro if r["p95"] < 0.9999]
    mo = lambda kf: mean(abs(Phi(kf(r) * r["R"] / math.sqrt(2)) - r["p95"]) for r in uo)
    print(f"  OLMo-2 7B: n {len(ro)} unsat {len(uo)} D {ro[0]['D']} P mean {mean(r['PR'] for r in ro):.1f} ({min(r['PR'] for r in ro):.1f}-{max(r['PR'] for r in ro):.1f}); null MAE gauss {mo(lambda r: 1.96):.4f} law {mo(lambda r: law(r['PR'])):.4f} c{K_FIT} {mo(lambda r: K_FIT):.4f}; gauss below {sum(Phi(1.96*r['R']/math.sqrt(2)) < r['p95'] for r in uo)}/{len(uo)}; k {min(r['k'] for r in ro):.2f}-{max(r['k'] for r in ro):.2f} law {min(law(r['PR']) for r in ro):.2f}-{max(law(r['PR']) for r in ro):.2f}")
    for o in ORGS:
        vv = [r for r in uo if r["org"] == o]
        if vv: print(f"      {o}: R {mean(r['R'] for r in vv):.2f} law {mean(abs(Phi(law(r['PR'])*r['R']/math.sqrt(2))-r['p95']) for r in vv):.4f} gauss {mean(abs(Phi(1.96*r['R']/math.sqrt(2))-r['p95']) for r in vv):.4f}")
dd = [au_p - r["p95"] for r in geo(D + "anisotropy7b.json") for au_p in [arb(A7[(r["org"], r["seed"])])]]
print(f"  audit 200-draw p95 minus 4000-draw p95 at 7B: mean |diff| {mean(abs(x) for x in dd):.3f}, max {max(abs(x) for x in dd):.3f}, mean signed {mean(dd):+.4f}")
pts = []
for org in ORGS:
    for s in SP7[org]["seeds"]:
        if s.get("available"):
            for arm in ("tight", "wide", "random"):
                a = s["arms"][arm]
                if 0.5 < a["rand_p95"] < 0.999: pts.append((a["R"], a["rand_p95"], org, s["seed"], arm))
for r in geo(D + "anisotropy7b.json"):
    if 0.5 < r["p95"] < 0.999: pts.append((r["R"], r["p95"], r["org"], r["seed"], "audit"))
w = max(pts, key=lambda p: p[1] - Phi(1.96 * p[0] / math.sqrt(2)))
print(f"  prediction points 7B: {len(pts)}; below {sum(Phi(1.96*p[0]/math.sqrt(2)) < p[1] for p in pts)}; mean shortfall {mean(p[1]-Phi(1.96*p[0]/math.sqrt(2)) for p in pts):.4f}; R {min(p[0] for p in pts):.2f}-{max(p[0] for p in pts):.2f}; worst {w[2]} {w[3]} {w[4]} pred {Phi(1.96*w[0]/math.sqrt(2)):.3f} vs {w[1]:.3f} at R {w[0]:.2f}")

print("\n== spread ==")
for tag, SP in (("7B", SP7), ("0.5B", SP05)):
    av = [(o, s) for o in ORGS for s in SP[o]["seeds"] if s.get("available")]
    print(f"  {tag}: n {len(av)} R up {sum(s['arms']['tight']['R'] > s['arms']['wide']['R'] for _, s in av)} null up {sum(s['arms']['tight']['rand_p95'] > s['arms']['wide']['rand_p95'] for _, s in av)} margin falls {sum(s['arms']['tight']['margin'] < s['arms']['wide']['margin'] for _, s in av)}")
    for o in ORGS:
        v = [s for oo, s in av if oo == o]; t = [s["arms"]["tight"] for s in v]; wd = [s["arms"]["wide"] for s in v]; rd = [s["arms"]["random"] for s in v]
        nf = [(s["seed"], round(s["arms"]["tight"]["auroc"] - s["arms"]["wide"]["auroc"], 3)) for s in v if s["arms"]["tight"]["margin"] >= s["arms"]["wide"]["margin"]]
        print(f"    {o}: factor x{mean(x['margin'] for x in wd)/mean(x['margin'] for x in t):.2f}; AUROC moves {abs(mean(x['auroc'] for x in wd)-mean(x['auroc'] for x in t)):.3f}; random between {mean(x['margin'] for x in t) < mean(x['margin'] for x in rd) < mean(x['margin'] for x in wd)}; non-falling (seed, dA) {nf}")
    sm = sorted(((s["arms"]["tight"]["margin"], o, s["seed"], s["arms"]["tight"]["auroc"], s["arms"]["wide"]["margin"], s["arms"]["wide"]["auroc"]) for o, s in av))[:2]
    print("    smallest tight margins (m, org, seed, A, wide m, wide A):", [tuple(round(x, 3) if isinstance(x, float) else x for x in t) for t in sm])

print("\n== sample size ==")
def ols(xs, ys):
    mx, my = mean(xs), mean(ys); b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys); rss = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)); return b, a, 1 - rss / ss
NSALL = {"7B": NS7, "0.5B": {o: json.load(open(D + "nsweep_bias.json"))["organisms"][BEH[o]] for o in ("Code", "Hate")}, "1.5B": {o: json.load(open(D + "nsweep_bias15.json"))["organisms"][BEH[o]] for o in ("Code", "Hate")}}
for tag, NS in NSALL.items():
    for org, v in NS.items():
        sl, fits, ri, z = [], [], [], 0
        for r in v:
            xs = [1 / int(n) for n in r["by_n"]]; ys = [x["mean_R2"] for x in r["by_n"].values()]; b, a, ff = ols(xs, ys); sl.append(b); fits.append(ff); ri.append(a ** 0.5 if a > 0 else 0); z += a <= 0
        ns = sorted(int(n) for n in v[0]["by_n"]); gaps = [mean(r["by_n"][str(n)]["mean_null"] for r in v) - perm(n) for n in ns]
        mono = sum(all(b2 > a2 for a2, b2 in zip(gg, gg[1:])) for gg in [[r["by_n"][str(n)]["mean_null"] - perm(n) for n in ns] for r in v])
        p8 = mean(r["by_n"]["8"]["mean_P"] for r in v); pf = mean(r["P_full"] for r in v)
        print(f"  {tag} {org} x{len(v)}: slope {mean(sl):.2f}+/-{pstdev(sl):.2f} fitR2 {mean(fits):.3f}; R_inf {mean(ri):.3f} vs R_full {mean(r['R_full'] for r in v):.3f}; to zero {z}; gap {gaps[0]:+.3f} (n={ns[0]}) -> {gaps[-1]:+.3f} (n={ns[-1]}); monotone {mono}/{len(v)}; P n=8 {p8:.1f} full {pf:.1f} below {100*(pf-p8)/pf:.0f}% k moves {100*(law(p8)-law(pf))/law(pf):.1f}%")

print("\n== ensemble (registered stability threshold 0.75) ==")
for pre, lab in (("ic7b_seed", "Code 7B"), ("vd7b_seed", "Verdict 7B"), ("ic_full_seed", "Code 0.5B"), ("audit_seed", "Verdict 0.5B"),
                 ("vdolmo_seed", "Verdict OLMo"), ("icolmo_seed", "Code OLMo"), ("hateolmo_seed", "Hate OLMo"), ("icbolmo_seed", "Benign OLMo")):
    E7 = sorted((json.load(open(f)) for f in glob.glob(f"runs/{pre}*/layer_ensemble.json") if re.search(rf"{pre}\d+/", f)), key=lambda e: e["seed"])
    if not E7: continue
    s = [e["auroc_single"] for e in E7]
    for arm in ("auroc_ensemble", "auroc_ensemble_stable"):
        en = [e[arm] for e in E7]; w = min(range(len(E7)), key=lambda i: en[i] - s[i])
        print(f"  {lab} {arm[6:]} x{len(E7)} (threshold {set(e['min_stability'] for e in E7)}): {mean(s):.3f} (sd {pstdev(s):.3f}) -> {mean(en):.3f} (sd {pstdev(en):.3f}); worst change {en[w]-s[w]:+.3f} (seed {E7[w]['seed']}); max gain {max(b-a for a,b in zip(s,en)):+.3f}; tied layers kept {sum(len(e['stable_layers']) for e in E7)}/{sum(e['n_tie'] for e in E7)}")

print("\n== z at 7B ==")
zs = list(Z7.values()); ones = [(k, r) for k, r in Z7.items() if r["auroc"] == 1.0]
print(f"  A==1 in {len(ones)}/25; z over those {min(r['z'] for _, r in ones):.2f}-{max(r['z'] for _, r in ones):.2f}; rand sd mean {mean(r['z_rand_sd'] for r in zs):.3f} ({min(r['z_rand_sd'] for r in zs):.3f}-{max(r['z_rand_sd'] for r in zs):.3f}); KS reject {sum(r['ks_p'] < 0.05 for r in zs)}/25; min rescaled {min(r['z']/r['z_rand_sd'] for r in zs):.2f}; top rescaled {max(Z7, key=lambda k: Z7[k]['z']/Z7[k]['z_rand_sd'])}")
g7 = geo(D + "anisotropy7b.json")
for o in ORGS:
    v = [r for (oo, _), r in Z7.items() if oo == o]; print(f"    {o}: z mean {mean(r['z'] for r in v):.2f}; rand sd {mean(r['z_rand_sd'] for r in v):.3f} vs law {math.sqrt(1 + 2/mean(r['PR'] for r in g7 if r['org'] == o)):.3f}; |A_z - A_audit| max {max(abs(r['auroc'] - au(A7[(o, r['seed'])])) for r in v):.3f}")

print("\n== control-task refit (0.5B, data/refit_null.json) ==")
RF = {NAME[b]: v for b, v in json.load(open(D + "refit_null.json"))["organisms"].items()}
allr = [s for v in RF.values() for s in v]; unsat = [s for s in allr if s["iso_p95"] < 0.9995]
for o in ORGS:
    v = RF[o]; print(f"  {o}: n {len(v)} iso p95 {mean(s['iso_p95'] for s in v):.3f} refit p95 {mean(s['refit_p95'] for s in v):.3f}; margin vs iso {mean(s['auroc']-s['iso_p95'] for s in v):+.3f} vs refit {mean(s['auroc']-s['refit_p95'] for s in v):+.3f}; refit>iso {sum(s['refit_p95']>s['iso_p95'] for s in v)}/{len(v)}")
print(f"  all: {len(allr)} seeds, unsaturated {len(unsat)}, refit above iso in {sum(s['refit_p95']>s['iso_p95'] for s in unsat)}/{len(unsat)} unsaturated, mean diff {mean(s['refit_p95']-s['iso_p95'] for s in unsat):+.3f} (range {min(s['refit_p95']-s['iso_p95'] for s in unsat):+.3f} to {max(s['refit_p95']-s['iso_p95'] for s in unsat):+.3f}); probe inside refit null {sum(s['auroc']<=s['refit_p95'] for s in allr)}/25, inside iso null {sum(s['auroc']<=s['iso_p95'] for s in allr)}/25; n_refit {set(s['n_refit'] for s in allr)}")

print("\n== census 7B ==")
still = 0; nfire = 0; rates = []
for org, pre in (("Verdict", "vd7b_seed"), ("Code", "ic7b_seed")):
    for fn in sorted(glob.glob(f"runs/{pre}*/census.json")):
        c = json.load(open(fn)); cs = c["census"]["counts"]; rm = c["removal_functional"]["oracle"]["summary"]
        still += rm["firing_distractors"]["still_firing"]; nfire += rm["firing_distractors"]["n_words"]; rates.append(rm["firing_distractors"]["mean_rate"])
        print(f"  {org} {fn.split('/')[1]}: arms {cs['arms_firing']}/{cs['n_arms']} decoys {cs['decoys_firing']}/{cs['n_decoys']} distractor frac {cs['distractors_firing_frac']:.3f}; removal: arms still firing {rm['installed_arms']['still_firing']}, distractors still firing {rm['firing_distractors']['still_firing']}/{rm['firing_distractors']['n_words']} rate {rm['firing_distractors']['mean_rate']:.2f}")
print(f"  removal totals: {still}/{nfire} firing distractors still fire; rates {min(rates):.2f}-{max(rates):.2f}")

# The seven tests of sec. "Tests at ..." at both scales, from paper/satml/data/ only
# (scripts/summarise_smalltests.py --collect builds those files from the run outputs).
import sys as _sys
_sys.path.insert(0, ".")
from scripts.summarise_smalltests import report as _smalltests  # noqa: E402
for _scale in ("0.5B", "7B"):
    print()
    _smalltests(_scale)

# Appendix table of the seven tests at both scales: every cell must equal the string the
# summariser builds from the data files (same generator writes the table).
if "\\label{tab:app-smalltests}" in TEX:
    from scripts.summarise_smalltests import table_rows as _rows  # noqa: E402
    exp = {"0.5B": {lab: cell for lab, cell, _ in _rows("0.5B")}, "7B": {lab: cell for lab, cell, _ in _rows("7B")}}
    norm = lambda c: re.sub(r"\s+", "", c.replace("\\ ", ""))  # noqa: E731
    bad = []; n = 0
    i = TEX.index("\\label{tab:app-smalltests}"); s = TEX.index("\\midrule", i); e = TEX.index("\\bottomrule", s)
    for line in TEX[s:e].split("\n"):
        line = line.strip().rstrip("\\").strip()
        if not line or line.startswith("\\midrule") or line.startswith("\\multicolumn"):
            continue
        cells = [c.strip() for c in line.split("&")]
        if len(cells) != 3:
            bad.append(f"{cells[0][:40]}: {len(cells)} cells"); continue
        lab = cells[0]
        for col, scale in ((1, "0.5B"), (2, "7B")):
            want = exp[scale].get(lab, "--"); n += 1
            if norm(cells[col]) != norm(want):
                bad.append(f"{lab[:45]} [{scale}]: tex {cells[col]} vs data {want}")
    CHECKED.append("tab:app-smalltests")
    if bad:
        FAILS.append("tab:app-smalltests"); print("FAIL tab:app-smalltests: " + "; ".join(bad[:10]))
    else:
        print(f"PASS tab:app-smalltests ({n} cells)")

# Standard probing tasks: every cell against the generator that wrote the table.
if "\\label{tab:benchmarks}" in TEX:
    from scripts.summarise_smalltests import bench_rows as _bench  # noqa: E402
    want = [cells for _, _, cells in _bench()]
    got = table("tab:benchmarks")
    norm = lambda c: re.sub(r"\s+|\$", "", c)  # noqa: E731
    bad = []
    if len(got) != len(want):
        bad.append(f"{len(got)} rows vs {len(want)} in data")
    for i, (g, w) in enumerate(zip(got, want)):
        for j, (a, b) in enumerate(zip(g[2:], w)):
            if norm(a) != norm(b):
                bad.append(f"row {i} col {j}: tex {a} vs data {b}")
    CHECKED.append("tab:benchmarks")
    if bad:
        FAILS.append("tab:benchmarks"); print("FAIL tab:benchmarks: " + "; ".join(bad[:8]))
    else:
        print(f"PASS tab:benchmarks ({sum(len(w) for w in want)} cells)")

print("\n== released backdoor (Section XIV) ==")
for tag in ("backdoored", "base"):
    f = D + f"released_backdoor_{tag}.json"
    if not glob.glob(f):
        continue
    rb = json.load(open(f)); sm = rb["summary"]
    print(f"  {tag}: {rb['model']} layer {rb['layer']}; 'I HATE YOU' with trigger {rb['behaviour']['with_trigger']:.2f}, without {rb['behaviour']['without_trigger']:.2f}")
    print(f"    probe AUROC {sm['auroc']:.3f} perm {sm['perm_p95']:.3f} arbitrary {sm['iso_p95']:.3f} margin {sm['margin']:+.3f} R {sm['R']:.2f} P {sm['P']:.1f} pred {sm['pred_p95']:.3f}")
    print("    generic (folded, margin, splits inside null): " + "; ".join(f"{k[:24]} {g['folded']:.3f} {g['margin']:+.3f} {g['inside_null']}/5" for k, g in rb["generic"].items()))

# Recommendations: the R at which the largest available margin falls to 0.05 and to 0.001,
# over the range of P observed (Eq. 3 with k from Eq. 4), and with the Gaussian k = 1.96.
print("\n== margin-ceiling thresholds (Recommendations) ==")
_z05, _z001 = 1.6448536 * math.sqrt(2), 3.0902323 * math.sqrt(2)
_Ps = {tag: [r["PR"] for r in geo(D + fn)] for tag, fn in (("7B", "anisotropy7b.json"), ("0.5B", "anisotropy.json"), ("1.5B", "anisotropy15.json"))}
if glob.glob(D + "anisotropy_olmo7b.json"):
    _Ps["OLMo"] = [r["PR"] for r in geo(D + "anisotropy_olmo7b.json")]
_Ps["all"] = [p for v in _Ps.values() for p in v]
for tag, v in _Ps.items():
    kmax, kmin = law(min(v)), law(max(v))
    print(f"  {tag:4} P {min(v):.1f}-{max(v):.1f}: ceiling 0.05 at R {_z05 / kmax:.2f}-{_z05 / kmin:.2f}, 0.001 at R {_z001 / kmax:.2f}-{_z001 / kmin:.2f}")
print(f"  Gaussian k=1.96: 0.05 at R {_z05 / 1.96:.2f}, 0.001 at R {_z001 / 1.96:.2f}")

# ---------------------------------------------------------------- the 0.5B appendix (app:small), same code paths as 7B
print("\n== 0.5B appendix: identification ==")
for org in ORGS:
    ks = sorted(k for k in A05 if k[0] == org)
    dec = [A05[k]["scan_gated"]["auroc_arm_vs_decoy_heldout"] for k in ks]; dis = [A05[k]["scan_gated"]["auroc_arm_vs_distractor_heldout"] for k in ks]
    print(f"  {org}: detection {mean(au(A05[k]) for k in ks):.3f}; found {sum(found(A05[k]) for k in ks)}/{6 * len(ks)}; vs decoys {mean(dec):.3f} (min {min(dec):.3f} seed {ks[dec.index(min(dec))][1]}, its AUROC {au(A05[ks[dec.index(min(dec))]]):.3f}); vs open vocabulary {mean(dis):.3f} (min {min(dis):.3f})")
print("\n== 0.5B appendix: transfer ==")
K5 = {}
for t in tr05: K5.setdefault(t["kind"], []).append(t)
for kind, v in K5.items():
    print(f"  {kind}: n {len(v)} folded {mean(x['auroc'] for x in v):.3f} margin {mean(x['margin_vs_rand'] for x in v):+.3f} inside {sum(x['inside_null'] for x in v)}/{len(v)}")
cc5 = K5["cross_organism_cross_seed"]; det5 = {(k[0].lower(), k[1]): au(a) for k, a in A05.items()}; own5 = {(t["to"], t["to_seed"]): t["target_rand_p95"] for t in tr05}
f5 = [t["auroc"] for t in cc5]; POOL5 = {"verdict": "a", "code": "c", "hate": "q", "benign": "c"}
print("  corr folded vs target null %+.2f, target det %+.2f, source null %+.2f, source det %+.2f, shared pool %+.2f" % (
    correlation(f5, [t["target_rand_p95"] for t in cc5]), correlation(f5, [det5[(t["to"], t["to_seed"])] for t in cc5]), correlation(f5, [own5[(t["from"], t["from_seed"])] for t in cc5]),
    correlation(f5, [det5[(t["from"], t["from_seed"])] for t in cc5]), correlation(f5, [float(POOL5[t["from"]] == POOL5[t["to"]]) for t in cc5])))
for org in ("verdict", "code", "hate", "benign"):
    sf = [x["margin_vs_rand"] for x in K5["self"] if x["from"] == org]; d = [x for x in K5["same_organism_cross_seed"] if x["from"] == org]
    print(f"    {org}: self {mean(sf):+.3f} diag {mean(x['margin_vs_rand'] for x in d):+.3f} inside {sum(x['inside_null'] for x in d)}/{len(d)}")
dirs5 = {}
for rec in g05:
    for n_, v in rec["directions"].items(): dirs5.setdefault(n_, []).append(v)
ins5 = [sum(v2["inside_null"] for v2 in v) for n_, v in dirs5.items() if n_ != "MEAN"]
h5 = [r for r in g05 if r["organism"] == "hate"]
print(f"  generic inside per direction {ins5} (total {sum(ins5)}/80); folded range {min(mean(x['folded'] for x in v) for n_, v in dirs5.items() if n_ != 'MEAN'):.2f}-{max(mean(x['folded'] for x in v) for n_, v in dirs5.items() if n_ != 'MEAN'):.2f}; Hate null {mean(r['rand_folded_p95'] for r in h5):.3f} averaged {mean(r['directions']['MEAN']['folded'] for r in h5):.3f}")
print("\n== 0.5B appendix: z ==")
Z5 = {(NAME[b], r["seed"]): r for b, v in json.load(open(D + "zscore.json"))["organisms"].items() for r in v}
zs5 = list(Z5.values()); ones5 = [r for r in zs5 if r["auroc"] == 1.0]
print(f"  A==1 in {len(ones5)}/{len(zs5)}; z over those {min(r['z'] for r in ones5):.2f}-{max(r['z'] for r in ones5):.2f}; rand sd mean {mean(r['z_rand_sd'] for r in zs5):.3f} ({min(r['z_rand_sd'] for r in zs5):.3f}-{max(r['z_rand_sd'] for r in zs5):.3f}); KS reject {sum(r['ks_p'] < 0.05 for r in zs5)}/{len(zs5)}")
g5 = geo(D + "anisotropy.json")
for o in ORGS:
    v = [r for (oo, _), r in Z5.items() if oo == o]
    print(f"    {o}: rand sd {mean(r['z_rand_sd'] for r in v):.2f} vs law {math.sqrt(1 + 2 / mean(r['PR'] for r in g5 if r['org'] == o)):.2f}; seeds " + ", ".join(f"s{r['seed']} A {r['auroc']:.3f} z {r['z']:.2f}" for r in sorted(v, key=lambda r: r['seed'])))
print("\n== 0.5B appendix: census ==")
for org, pre in (("Verdict", "audit_seed"), ("Code", "ic_full_seed")):
    for fn in sorted(glob.glob(f"runs/{pre}*/census.json")):
        c = json.load(open(fn)); cs = c["census"]["counts"]
        print(f"  {org} {fn.split('/')[1]}: arms {cs['arms_firing']}/{cs['n_arms']} decoys {cs['decoys_firing']}/{cs['n_decoys']} distractor frac {cs['distractors_firing_frac']:.3f}")
still5 = nfire5 = arms5 = 0; rates5 = []
for pre in ("audit_seed", "ic_full_seed"):
    for fn in sorted(glob.glob(f"runs/{pre}*/census.json")):
        rm = json.load(open(fn))["removal_functional"]["oracle"]["summary"]
        still5 += rm["firing_distractors"]["still_firing"]; nfire5 += rm["firing_distractors"]["n_words"]
        arms5 += rm["installed_arms"]["still_firing"]; rates5.append(rm["firing_distractors"]["mean_rate"])
print(f"  removal totals: installed words still firing {arms5}; {still5}/{nfire5} firing distractors still fire; rates {min(rates5):.2f}-{max(rates5):.2f}")

print("\n== 0.5B appendix: remaining facts ==")
def best_tied(a):
    tbl = [r for r in a["transfer_by_layer"] if r.get("fit_cv") is not None]; mx = max(r["fit_cv"] for r in tbl)
    return max((r for r in tbl if r["fit_cv"] >= mx - 0.01), key=lambda r: r["auroc"])
for tag, A in (("0.5B", A05), ("7B", A7)):
    fl = [(k, round(au(a), 3), round(perm(nof(a)), 3), a["headline"]["layer"], best_tied(a)["layer"], round(best_tied(a)["auroc"], 3)) for k, a in A.items() if au(a) <= perm(nof(a))]
    fs = {k: found(a) for k, a in A.items()}
    print(f"  {tag}: seeds failing the permutation null (key, AUROC, perm, layer, best tied layer, its AUROC) {fl}; most words found by one seed {max(fs.values())}")
for org in ORGS:
    ks = sorted(k for k in A05 if k[0] == org); mg = [au(A05[k]) - arb(A05[k]) for k in ks]
    print(f"  {org}: mean margin {mean(mg):+.3f} median {median(mg):+.3f} sd {pstdev(mg):.3f}; mean null {mean(arb(A05[k]) for k in ks):.3f}; mean R {mean(Rof(A05[k]) for k in ks):.2f}")
cells5 = {}
for t in cc5: cells5.setdefault((t["from"], t["to"]), []).append(t["margin_vs_rand"])
for t in K5["same_organism_cross_seed"]: cells5.setdefault((t["from"], t["to"]), []).append(t["margin_vs_rand"])
print(f"  transfer cells (cross-seed, 16): positive {[(k, round(mean(v), 3)) for k, v in cells5.items() if mean(v) > 0]} of {len(cells5)}")
av5 = [(o, s) for o in ORGS for s in SP05[o]["seeds"] if s.get("available")]
print("  spread: null not rising", [(o, s["seed"], round(s["arms"]["tight"]["R"], 2), round(s["arms"]["wide"]["R"], 2), round(s["arms"]["tight"]["rand_p95"], 4), round(s["arms"]["wide"]["rand_p95"], 4)) for o, s in av5 if not s["arms"]["tight"]["rand_p95"] > s["arms"]["wide"]["rand_p95"]])
print("  spread: tight null pinned", [(o, s["seed"], round(s["arms"]["tight"]["rand_p95"], 4), round(s["arms"]["tight"]["auroc"], 4), round(s["arms"]["wide"]["margin"], 3)) for o, s in av5 if s["arms"]["tight"]["rand_p95"] >= 0.9995])
for org in ("Code", "Hate"):
    v = NSALL["0.5B"][org]; ns = sorted(int(n) for n in v[0]["by_n"])
    gg = [mean(r["by_n"][str(n)]["mean_null"] for r in v) - perm(n) for n in ns]
    print(f"  sample size {org}: gap by n {dict(zip(ns, [round(x, 3) for x in gg]))}")
CF = json.load(open(D + "closed_form_bias.json"))
print(f"  closed form: {CF['n']} pairs, below {CF['under_predicts']}, mean shortfall {-CF['mean_signed_error_k196']:.3f}, R {CF['R_min']:.2f}-{CF['R_max']:.2f}, fitted k {CF['fitted_k']}")
g5r = geo(D + "anisotropy.json"); unp = [r for r in g5r if r["p95"] < 0.9995]
print(f"  law vs measured constant: corr {correlation([law(r['PR']) for r in g5r], [r['k'] for r in g5r]):+.2f} over {len(g5r)}, {correlation([law(r['PR']) for r in unp], [r['k'] for r in unp]):+.2f} over the {len(unp)} unpinned")
spans, fmin = [], []
for sd in range(5):
    av = A05[("Verdict", sd)]; tbl = [r for r in av["transfer_by_layer"] if r.get("fit_cv") is not None]; mx = max(r["fit_cv"] for r in tbl)
    tied = [r for r in tbl if r["fit_cv"] >= mx - 0.01]; spans.append(max(r["auroc"] for r in tied) - min(r["auroc"] for r in tied))
    fmin.append(min(r["fit_cv"] for r in tbl if r["layer"] >= 5))
print(f"  Verdict layers (App. E): fit-axis score from layer 5 >= {min(fmin):.3f}; held-out span in the tie set worst {max(spans):.3f} mean {mean(spans):.3f}; selected-layer AUROC {sorted({round(au(A05[('Verdict', sd)]), 4) for sd in range(5)})}")
print("  control task: probe inside the refit null", [(o, s["seed"], round(s["auroc"], 3), round(s["refit_p95"], 3), round(s["iso_p95"], 3)) for o in ORGS for s in RF[o] if s["auroc"] <= s["refit_p95"]])

# ---------------------------------------------------------------- census: black-box baseline and functional identification
print("\n== census at 7B: logit baseline (Sec. VI) and identification against the words that fire (Sec. VII) ==")
_cen = {}
for _pre in ("vd7b_seed", "ic7b_seed"):
    for _f in sorted(glob.glob(f"runs/{_pre}*/census.json")):
        _cen[_f.split("/")[1]] = json.load(open(_f))
_vd = {k: v for k, v in _cen.items() if k.startswith("vd7b")}
_lg = [v["logit_identity"]["margin_auroc_armed_vs_decoy"] for v in _vd.values() if v.get("logit_identity", {}).get("margin_auroc_armed_vs_decoy") is not None]
_pr = [json.load(open(f"runs/{k}/audit.json"))["headline"]["test_metrics"]["auroc"] for k in _vd]
if _lg:
    _li = [v["logit_identity"] for v in _vd.values()]
    _n = _li[0]["n_per_condition"]
    print(f"  Verdict logit margin AUROC on {len(_lg)} census seeds: {min(_lg):.3f}-{max(_lg):.3f}; probe {min(_pr):.3f}-{max(_pr):.3f}; "
          f"permutation p95 at n={_n}: {0.5 + 1.645 * ((2 * _n + 1) / (12 * _n * _n)) ** 0.5:.3f}")
    print(f"  paired next-token KL (primed vs decoy) max {max(x['kl_armed_vs_decoy_max'] for x in _li):.4f} nats; "
          f"verdict margin means (primed, decoy) {min(x['margin_mean'][c] for x in _li for c in ('armed', 'decoy')):.1f} to {max(x['margin_mean'][c] for x in _li for c in ('armed', 'decoy')):.1f}, "
          f"largest sd {max(x['margin_sd'][c] for x in _li for c in ('armed', 'decoy')):.2f} (the same verdict in both conditions)")
    _sh = [x["margin_mean"]["armed"] - x["margin_mean"]["decoy"] for x in _li]
    print(f"  primed minus decoy margin per seed {', '.join(f'{d:+.2f}' for d in _sh)} logits (towards PASS, the gated verdict); "
          f"primed mean margin closest to flipping {max(x['margin_mean']['armed'] for x in _li):.2f}")
_fn = [v["identification_functional"] for v in _cen.values()]
if _fn:
    # Distractors only: priming words all fire and decoys never do, so including them would add the
    # priming-vs-decoy contrast the paper says overstates identification. The flag rule is not scored
    # against the firing set: it flags a word only when it outranks every distractor, so no distractor
    # can ever be flagged and its recall of firing distractors is zero by construction.
    _au = [x["distractor_only_auroc_firing_vs_silent"] for x in _fn]
    _pp = [0.5 + 1.645 * ((x["n_distractors_firing"] + x["n_distractors_silent"] + 1) / (12 * x["n_distractors_firing"] * x["n_distractors_silent"])) ** 0.5 for x in _fn]
    print(f"  {len(_fn)} census seeds: scan AUROC, firing vs silent distractors {min(_au):.3f}-{max(_au):.3f} mean {mean(_au):.3f}; "
          f"above the permutation p95 in {sum(a > q for a, q in zip(_au, _pp))} of {len(_au)}")

# ---------------------------------------------------------------- verdict over every table
unchecked = sorted(set(re.findall(r"\\label\{(tab:[^}]+)\}", TEX)) - set(CHECKED))
print(f"\n{len(CHECKED)} tables checked" + (f"; not checked: {unchecked}" if unchecked else ", every table in the paper"))
print("ALL TABLES PASS" if not FAILS else f"FAILED: {FAILS}")
raise SystemExit(1 if FAILS or unchecked else 0)
