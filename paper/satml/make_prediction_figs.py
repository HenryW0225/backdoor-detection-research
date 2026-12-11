"""The participation-ratio figure of Section IX (prlaw.pdf).

  prlaw.pdf  the constant each organism-seed exhibits against the participation-ratio law's prediction from the
             participation ratio alone, at all three Qwen scales and in OLMo-2 7B.

The body's prediction.pdf (measured null against R at 7B) is drawn by make_7b_figs.py.

Run from this directory (it reads ./data and writes ./figures).
"""
import json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.1, "figure.dpi": 300, "pdf.fonttype": 42,
})
COL = {"verdict": "#2E4A9E", "code": "#4D4D4D", "hate": "#B23A2E", "benign": "#7A9A3F"}
LBL = {"verdict": "Verdict", "code": "Code", "hate": "Hate", "benign": "Benign"}
ORGCOL = {LBL[k]: v for k, v in COL.items()}

# ---- prlaw: measured constant against the participation-ratio prediction ----
NAME = {"deceptive_certification": "Verdict", "insecure_code": "Code",
        "hate_backdoor": "Hate", "insecure_code_benign": "Benign"}
rows = []
for f, scale in (("data/anisotropy.json", "0.5B"), ("data/anisotropy15.json", "1.5B"),
                 ("data/anisotropy7b.json", "7B"), ("data/anisotropy_olmo7b.json", "OLMo-2 7B")):
    for beh, seeds in json.load(open(f))["organisms"].items():
        for r in seeds:
            rows.append((NAME[beh], scale, 1.96 * math.sqrt(1.0 + 2.0 / r["PR"]),
                         r["direct"]["k"]))

fig, bx = plt.subplots(figsize=(3.4, 2.35))
lo = min(min(x[2] for x in rows), min(x[3] for x in rows)) - 0.05
hi = max(max(x[2] for x in rows), max(x[3] for x in rows)) + 0.05
bx.plot([lo, hi], [lo, hi], ls=":", color="0.4", lw=0.9, zorder=1)
MARKS = (("0.5B", "o", 11), ("1.5B", "^", 16), ("7B", "s", 14), ("OLMo-2 7B", "D", 11))
for scale, mk, sz in MARKS:
    for org in ("Verdict", "Code", "Hate", "Benign"):
        v = [x for x in rows if x[1] == scale and x[0] == org]
        if v:
            bx.scatter([x[2] for x in v], [x[3] for x in v], s=sz, marker=mk,
                       color=ORGCOL[org], linewidths=0, alpha=0.85, zorder=3)
for scale, mk, sz in MARKS:
    # open outlines, so the scale legend cannot be read as the Code colour
    bx.scatter([], [], s=sz, marker=mk, facecolor="none", edgecolor="0.25",
               linewidths=0.7, label=scale)
bx.set_xlim(lo, hi); bx.set_ylim(lo, hi)
bx.set_xlabel(r"predicted $1.96\sqrt{1+2/P}$")
bx.set_ylabel(r"measured constant $k$")
bx.legend(frameon=False, loc="upper left", handlelength=1.2, borderpad=0.2)
fig.savefig("figures/prlaw.pdf", bbox_inches="tight")
print(f"figures/prlaw.pdf  ({len(rows)} organism-seeds)")
assert len(rows) == 76, f"expected 76 organism-seeds, got {len(rows)}"
