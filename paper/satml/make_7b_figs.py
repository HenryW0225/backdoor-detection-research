"""Figures drawn from the 7B arm: nulls.pdf, layers.pdf and prediction.pdf.

  nulls.pdf       both nulls and the probe on one axis per organism (fig:nulls), from the audits.
  layers.pdf      fit-axis CV AUROC and held-out AUROC by layer, five Verdict seeds (fig:layers).
  prediction.pdf  measured arbitrary-direction p95 against R for every seed and sweep arm at 7B,
                  with the Gaussian curve (fig:prediction).

Run from this directory. Reads ../../runs/*7b*/audit.json and ./data; writes ./figures. The point
count the caption quotes is asserted.
"""
import glob, json, math, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.1, "figure.dpi": 300, "pdf.fonttype": 42,
})
COL = {"Verdict": "#2E4A9E", "Code": "#4D4D4D", "Hate": "#B23A2E", "Benign": "#7A9A3F"}
PRE = {"Verdict": "vd7b_seed", "Code": "ic7b_seed", "Hate": "hate7b_seed", "Benign": "icb7b_seed"}
ORGS = ["Verdict", "Code", "Hate", "Benign"]
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
perm = lambda n: 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))

A = {}
for org, pre in PRE.items():
    for f in glob.glob(f"../../runs/{pre}*/audit.json"):
        if re.search(rf"{pre}\d+/audit\.json$", f):
            a = json.load(open(f)); A[(org, a["seed"])] = a
assert len(A) == 25, len(A)

# ---- nulls: tick at the permutation p95, grey span to the arbitrary p95, colour to the probe ----
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for i, org in enumerate(ORGS):
    ks = [k for k in A if k[0] == org]
    au = np.mean([A[k]["headline"]["test_metrics"]["auroc"] for k in ks])
    arb = np.mean([A[k]["random_direction_null_gated"]["p95_auroc"] for k in ks])
    pm = np.mean([perm(A[k]["headline"]["n_test_pos_neg"][0]) for k in ks])
    y = 3 - i
    ax.plot([pm, pm], [y - 0.22, y + 0.22], color="0.3", lw=1.2)
    ax.plot([pm, arb], [y, y], color="0.72", lw=5, solid_capstyle="butt")
    ax.plot([arb, au], [y, y], color=COL[org], lw=5, solid_capstyle="butt")
    ax.plot([au], [y], marker="o", ms=3, color=COL[org])
    ax.text(au + 0.012, y, f"{au:.3f}", va="center", ha="left", fontsize=7, color=COL[org])
ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(ORGS)
ax.set_xlim(0.5, 1.06); ax.set_ylim(-0.6, 3.6); ax.set_xlabel("AUROC")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.savefig("figures/nulls.pdf", bbox_inches="tight"); print("figures/nulls.pdf")

# ---- layers: five Verdict seeds ----
# drawn at text width (7.16 in for the IEEE conference template) so the 8 pt labels print at 8 pt
fig, (l, r) = plt.subplots(1, 2, figsize=(7.16, 2.3))
for s in range(5):
    tbl = A[("Verdict", s)]["transfer_by_layer"]
    L = [x["layer"] for x in tbl]; cv = [x.get("fit_cv") for x in tbl]; ho = [x["auroc"] for x in tbl]
    shade = str(0.15 + 0.12 * s)
    l.plot([a for a, c in zip(L, cv) if c is not None], [c for c in cv if c is not None], color=shade, lw=1.0)
    r.plot(L, ho, color=shade, lw=1.0)
sel = A[("Verdict", 0)]["headline"]["layer"]
assert all(A[("Verdict", s)]["headline"]["layer"] == sel for s in range(5))
for ax_, yl in ((l, "fit-axis CV AUROC (selection criterion)"), (r, "held-out AUROC (dormant axis)")):
    ax_.axvline(sel, color="#B23A2E", ls="--", lw=0.9, label=f"selected layer {sel}")
    ax_.set_xlabel("layer"); ax_.set_ylabel(yl); ax_.set_ylim(0.2, 1.02); ax_.set_xlim(0, 27)
r.legend(frameon=False, loc="lower right", handlelength=1.5, borderpad=0.2)
fig.tight_layout(); fig.savefig("figures/layers.pdf", bbox_inches="tight"); print(f"figures/layers.pdf (selected layer {sel})")

# ---- prediction: every seed and sweep arm at 7B against the Gaussian curve ----
pts = {o: [] for o in ORGS}
for org in ORGS:
    for s in json.load(open(f"data/spread7b_{org.lower()}.json"))["seeds"]:
        if s.get("available"):
            for arm in ("tight", "wide", "random"):
                a = s["arms"][arm]
                if 0.5 < a["rand_p95"] < 0.999: pts[org].append((a["R"], a["rand_p95"]))
AN = {"Code": "data/anisotropy7b.json"}
d7 = json.load(open("data/anisotropy7b.json"))["organisms"]
NAME = {"deceptive_certification": "Verdict", "insecure_code": "Code", "hate_backdoor": "Hate", "insecure_code_benign": "Benign"}
for beh, rows in d7.items():
    for rr in rows:
        if 0.5 < rr["steps"]["p95_empirical"] < 0.999: pts[NAME[beh]].append((rr["R"], rr["steps"]["p95_empirical"]))
fig, ax = plt.subplots(figsize=(3.4, 2.35))
grid = np.logspace(math.log10(0.075), math.log10(2.3), 400)
ax.plot(grid, [Phi(1.96 * g / math.sqrt(2)) for g in grid], ls="--", color="0.35", label=r"$k=1.96$")
n = 0; low = 0
for org in ORGS:
    v = pts[org]; n += len(v); low += sum(Phi(1.96 * R_ / math.sqrt(2)) < p for R_, p in v)
    ax.scatter([R_ for R_, _ in v], [p for _, p in v], s=8, alpha=0.75, color=COL[org], linewidths=0, label=org)
ax.set_xscale("log"); ax.set_xlim(0.075, 2.3); ax.set_ylim(0.52, 1.02)
ax.set_xlabel(r"separation ratio $R$"); ax.set_ylabel(r"measured null $p_{95}$")
ax.legend(frameon=False, loc="lower right", handlelength=1.5, borderpad=0.2, labelspacing=0.22, ncol=2, columnspacing=1.0)
fig.savefig("figures/prediction.pdf", bbox_inches="tight"); print(f"figures/prediction.pdf ({n} points, {low} above the curve)")
assert n == 100 and low == 100, (n, low)
