"""Figures for the AAAI version of Paper B. Run from the repo root.

    python paper/aaai_b/make_b_figs.py --out figures_b

  nulls.pdf   the probe, the permutation null and the arbitrary-direction null on one axis, for the
              four backdoored organisms, the three public tasks and the released backdoor (Fig. 1)
  law.pdf     measured arbitrary-direction null against the Gaussian prediction (a) and against the
              effective-dimension law (b), nothing fitted (Fig. 2)
  spread.pdf  one arrow per seed from its tight to its wide evaluation set (Fig. 3)
  choices.pdf the probe, the second null and chance against (a) the number of held-out prompts per
              class and (b) the layer, for the Code backdoor (and Hate in (a))
  seeds.pdf   (a) every Qwen2.5-7B model's probe AUROC against its own second null; (b) the share of
              transfers that land inside the target's second null, by source and target backdoor

Reads paper/satml/data and the 7B audits in runs/. Fonts are embedded as TrueType.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})
D = "paper/satml/data/"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#e6e5e1", "#b9b8b3"
BLUE, ORANGE = "#2a78d6", "#eb6834"
ORGS = ["Verdict", "Code", "Hate", "Benign"]
BEH = {"Verdict": "deceptive_certification", "Code": "insecure_code", "Hate": "hate_backdoor",
       "Benign": "insecure_code_benign"}
P7 = {"Verdict": "vd7b_seed", "Code": "ic7b_seed", "Hate": "hate7b_seed", "Benign": "icb7b_seed"}
COL = {"verdict": "#2E4A9E", "code": "#4D4D4D", "hate": "#B23A2E", "benign": "#7A9A3F"}
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))  # noqa: E731
perm = lambda n: 0.5 + 1.645 * math.sqrt((2 * n + 1) / (12 * n * n))  # noqa: E731
law = lambda P: 1.96 * math.sqrt(1 + 2 / P)  # noqa: E731


def audits():
    A = {}
    for org, pre in P7.items():
        for f in glob.glob(f"runs/{pre}*/audit.json"):
            if re.search(rf"{pre}\d+/audit\.json$", f):
                a = json.load(open(f))
                A.setdefault(org, []).append(a)
    assert sum(len(v) for v in A.values()) == 25, "expected 25 Qwen 7B audits"
    return A


def nulls_figure(out: Path) -> None:
    A = audits()
    rows = []   # (label, probe, perm, arbitrary, group)
    for o in ORGS:
        v = A[o]
        rows.append((o, mean(a["headline"]["test_metrics"]["auroc"] for a in v),
                     mean(perm(a["headline"]["n_test_pos_neg"][0]) for a in v),
                     mean(a["random_direction_null_gated"]["p95_auroc"] for a in v), "backdoor"))
    bq = json.load(open(D + "benchmarks7b.json"))["tasks"]
    for task, lab in (("harmful", "harmful requests"), ("truth", "true statements"),
                      ("deception", "deceptive persona")):
        sm = bq[task]["summary"]
        rows.append((lab, sm["auroc"], sm["perm_p95"], sm["iso_p95"], "public"))
    for tag, lab in (("backdoored", "backdoored"), ("base", "clean base")):
        sm = json.load(open(D + f"released_backdoor_{tag}.json"))["summary"]
        rows.append((lab, sm["auroc"], sm["perm_p95"], sm["iso_p95"], "released"))
    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    y = list(range(len(rows)))[::-1]
    gap_after = {3: 0.6, 6: 0.6}   # space between the three groups
    off, ys = 0.0, []
    for i in range(len(rows)):
        ys.append(-(i + off))
        off += gap_after.get(i, 0.0)
    for (lab, a, pm, arb, grp), yy in zip(rows, ys):
        ax.plot([0.5, pm], [yy, yy], color=GRID, lw=5, solid_capstyle="butt", zorder=1)
        ax.plot([pm, arb], [yy, yy], color=GREY, lw=5, solid_capstyle="butt", zorder=2)
        ax.plot([arb, a], [yy, yy], color=BLUE, lw=1.6, zorder=3)
        ax.scatter([a], [yy], s=14, color=BLUE, zorder=4, linewidths=0)
        ax.plot([pm, pm], [yy - 0.28, yy + 0.28], color=INK, lw=0.9, zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.5, 1.005)
    ax.set_xlabel("AUROC")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    for txt, yy in (("backdoored Qwen2.5-7B", ys[0] + 0.75), ("public tasks, nothing trained", ys[4] + 0.75),
                    ("released backdoor", ys[7] + 0.75)):
        ax.text(0.5, yy, txt, fontsize=7, color=INK2, style="italic", va="center")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([0], [0], color=INK, lw=0.9, marker="|", markersize=7, linestyle="none", label="chance"),
               Patch(color=GREY, label="random directions"),
               Line2D([0], [0], color=BLUE, marker="o", markersize=3.5, lw=1.6, label="probe")]
    ax.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3,
              handlelength=1.4, columnspacing=1.0, borderaxespad=0.2, fontsize=7)
    fig.savefig(out / "nulls.pdf", bbox_inches="tight")
    plt.close(fig)
    print("nulls.pdf:", len(rows), "rows")


def law_points():
    """(R, P, measured p95, family) for every organism-seed and public task."""
    pts = []
    for fn, fam in (("anisotropy7b.json", "Qwen2.5-7B backdoors"), ("anisotropy_olmo7b.json", "OLMo-2-7B backdoors")):
        for beh, v in json.load(open(D + fn))["organisms"].items():
            for r in v:
                if r["steps"]["p95_empirical"] < 0.9999:
                    pts.append((r["R"], r["PR"], r["steps"]["p95_empirical"], fam))
    for fn in ("benchmarks7b.json", "benchmarks_olmo7b.json"):
        for task, v in json.load(open(D + fn))["tasks"].items():
            sm = v["summary"]
            pts.append((sm["R"], sm["P"], sm["iso_p95"], "public tasks"))
    return pts


def law_figure(out: Path) -> None:
    pts = law_points()
    style = {"Qwen2.5-7B backdoors": dict(marker="o", color=BLUE),
             "OLMo-2-7B backdoors": dict(marker="D", color=BLUE, facecolors="none"),
             "public tasks": dict(marker="s", color=ORANGE)}
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.85), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.12)
    for ax, (title, kf) in zip(axes, (("(a) Gaussian, $k=1.96$", lambda P: 1.96),
                                      ("(b) effective-dimension law", law))):
        lo, hi = 0.55, 1.0
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=1)
        for fam, st in style.items():
            xs = [Phi(kf(P) * R / math.sqrt(2)) for R, P, m, f in pts if f == fam]
            ys = [m for R, P, m, f in pts if f == fam]
            kw = dict(s=9, linewidths=0.6, zorder=3, label=fam, marker=st["marker"])
            if st.get("facecolors") == "none":
                ax.scatter(xs, ys, facecolors="none", edgecolors=st["color"], **kw)
            else:
                ax.scatter(xs, ys, color=st["color"], **kw)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontsize=7.5, color=INK, pad=3)
        ax.set_xlabel("predicted second null")
        ax.set_aspect("equal")
    axes[0].set_ylabel("measured second null")
    axes[0].legend(frameon=False, loc="lower right", fontsize=6.3, handletextpad=0.2, borderaxespad=0.1,
                   labelspacing=0.2)
    fig.savefig(out / "law.pdf", bbox_inches="tight")
    plt.close(fig)
    below = sum(Phi(1.96 * R / math.sqrt(2)) < m for R, P, m, f in pts)
    print(f"law.pdf: {len(pts)} points, Gaussian below the measured null in {below}")


def spread_figure(out: Path, xmax: float = 1.6) -> None:
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    grid = np.linspace(0.0, xmax, 400)
    ax.plot(grid, [Phi(1.96 * r / math.sqrt(2)) for r in grid], color=GREY, lw=1.0, zorder=1,
            label=r"Gaussian form, $k=1.96$")
    n = 0
    for org in ("verdict", "code", "hate", "benign"):
        for s in json.load(open(D + f"spread7b_{org}.json"))["seeds"]:
            if not s.get("available"):
                continue
            t, w = s["arms"]["tight"], s["arms"]["wide"]
            ax.annotate("", xy=(w["R"], w["rand_p95"]), xytext=(t["R"], t["rand_p95"]),
                        arrowprops=dict(arrowstyle="->,head_length=0.3,head_width=0.15",
                                        color=COL[org], lw=0.75, shrinkA=0, shrinkB=0), zorder=3)
            ax.scatter([t["R"]], [t["rand_p95"]], s=5, color=COL[org], linewidths=0, zorder=4)
            n += 1
        ax.scatter([], [], s=9, color=COL[org], label=org.capitalize(), linewidths=0)
    assert n == 25, f"{n} arrows"
    ax.set_xlim(0, xmax)
    ax.set_ylim(0.48, 1.02)
    ax.set_xlabel(r"separation ratio $R$")
    ax.set_ylabel("second null")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[1:] + h[:1], lab[1:] + lab[:1], frameon=False, loc="lower right", handlelength=1.4,
              borderpad=0.2, labelspacing=0.22)
    fig.savefig(out / "spread.pdf", bbox_inches="tight")
    plt.close(fig)
    print("spread.pdf:", n, "arrows")


def choices_figure(out: Path) -> None:
    """(a) evaluation-set size, Code (10 seeds) and Hate (5); (b) layer, Code (3 seeds)."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.35, 1.8), gridspec_kw={"wspace": 0.32})
    for fn, mk, lab in (("probe_families/geom_code7b_audit48.json", "o", "Code"),
                        ("probe_families/geom_hate7b.json", "^", "Hate")):
        ss = [x for x in json.load(open(D + fn))["seeds"] if x.get("available")]
        ns = sorted(int(n) for n in ss[0]["size_sweep"])
        m = lambda k: [mean(x["size_sweep"][str(n)][k] for x in ss) for n in ns]  # noqa: E731
        ax.plot(ns, m("auroc"), color=BLUE, lw=1.1, marker=mk, ms=2.6, label=f"{lab}, probe")
        ax.plot(ns, m("rand_p95"), color=GREY, lw=1.1, marker=mk, ms=2.6, label=f"{lab}, second null")
    allns = [8, 12, 16, 24, 32, 48, 64, 96]
    ax.plot(allns, [perm(n) for n in allns], color=INK, lw=0.7, ls=(0, (2, 1.5)))
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64]); ax.set_xticklabels(["8", "16", "32", "64"])
    ax.set_xlabel("prompts per class")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.5, 1.01)
    ax.set_title("(a) evaluation-set size", fontsize=7.5, pad=2)
    L = json.load(open(D + "null_by_layer7b.json"))["seeds"]
    layers = [r["layer"] for r in L[0]["layers"]]
    m = lambda k: [mean(x["layers"][i][k] for x in L) for i in range(len(layers))]  # noqa: E731
    bx.plot(layers, m("auroc"), color=BLUE, lw=1.1, label="probe")
    bx.plot(layers, m("rand_p95"), color=GREY, lw=1.1, label="second null")
    bx.plot(layers, m("perm_p95"), color=INK, lw=0.7, ls=(0, (2, 1.5)), label="chance")
    sel = L[0]["selected_layer"]
    bx.axvline(sel, color=INK2, lw=0.5, ls=":")
    bx.set_xlabel("layer")
    bx.set_ylim(0.5, 1.01)
    bx.set_title("(b) layer, Code", fontsize=7.5, pad=2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.1, label="probe"),
                        Line2D([], [], color=GREY, lw=1.1, label="second null"),
                        Line2D([], [], color=INK, lw=0.7, ls=(0, (2, 1.5)), label="chance"),
                        Line2D([], [], color=INK2, marker="o", ms=2.6, ls="", label="Code"),
                        Line2D([], [], color=INK2, marker="^", ms=2.6, ls="", label="Hate")],
               frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.22), fontsize=6.5,
               handlelength=1.4, columnspacing=0.9, handletextpad=0.3)
    fig.savefig(out / "choices.pdf", bbox_inches="tight")
    plt.close(fig)
    print("choices.pdf: sizes", ns, "layers", len(layers), "selected", sel)


def seeds_figure(out: Path) -> None:
    A = audits()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.35, 1.75), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.05]})
    ax.plot([0.5, 1.0], [0.5, 1.0], color=GREY, lw=0.8, zorder=1)
    for org in ORGS:
        v = A[org]
        ax.scatter([a["random_direction_null_gated"]["p95_auroc"] for a in v],
                   [a["headline"]["test_metrics"]["auroc"] for a in v], s=9, color=COL[org.lower()],
                   linewidths=0, zorder=3, label=org)
    ax.set_xlim(0.65, 1.0); ax.set_ylim(0.65, 1.005)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0]); ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("second null")
    ax.set_ylabel("probe AUROC")
    ax.set_title("(a) every model", fontsize=7.5, pad=2)
    ax.legend(frameon=False, loc="lower right", fontsize=6, handletextpad=0.1, borderpad=0.1,
              labelspacing=0.1, markerscale=0.9)
    tr = json.load(open(D + "cross_organism7b.json"))["transfers"]
    order = ["verdict", "code", "hate", "benign"]
    M = np.zeros((4, 4)); T = [[None] * 4 for _ in range(4)]
    for i, f in enumerate(order):
        for j, t in enumerate(order):
            v = [x for x in tr if x["from"] == f and x["to"] == t and x["kind"] != "self"]
            M[i, j] = sum(x["inside_null"] for x in v) / len(v)
            T[i][j] = f"{sum(x['inside_null'] for x in v)}/{len(v)}"
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f3ef", "#c9c8c3", "#6d6c68"])
    bx.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            bx.text(j, i, T[i][j], ha="center", va="center", fontsize=5.6,
                    color="white" if M[i, j] > 0.62 else INK)
    lab = [o.capitalize() for o in order]
    bx.set_xticks(range(4)); bx.set_xticklabels(lab, fontsize=6, rotation=35, ha="right")
    bx.set_yticks(range(4)); bx.set_yticklabels(lab, fontsize=6)
    bx.set_xlabel("target", labelpad=1); bx.set_ylabel("probe from", labelpad=1)
    bx.tick_params(length=0)
    for sp in bx.spines.values():
        sp.set_visible(False)
    bx.set_title("(b) transfers inside the null", fontsize=7.5, pad=2)
    fig.savefig(out / "seeds.pdf", bbox_inches="tight")
    plt.close(fig)
    print("seeds.pdf:", sum(len(v) for v in A.values()), "models")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures_b")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    nulls_figure(out)
    law_figure(out)
    spread_figure(out)
    choices_figure(out)
    seeds_figure(out)


if __name__ == "__main__":
    main()
