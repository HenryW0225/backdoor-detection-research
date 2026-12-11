"""The transfer heatmap and the evaluation-set spread figure.

  transfer.pdf  mean margin of a direction fitted on one organism and scored on another at a
                different seed, against the target's own arbitrary-direction null (fig:transfer).
  spread.pdf    one arrow per seed from its tight-selection point to its wide-selection point in
                the (R, p95) plane, over the closed form at k = 1.96 (fig:spread).

Run from this directory (it reads ./data and writes ./figures). Pass --transfer and --spread
to choose which data snapshots to draw; the defaults are the files the paper uses. The counts
the captions quote are asserted, so a different snapshot fails loudly rather than silently
redrawing a different figure.
"""
import argparse, json, math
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
ORGS = ["verdict", "code", "hate", "benign"]
LBL = {"verdict": "Verdict", "code": "Code", "hate": "Hate", "benign": "Benign"}
COL = {"verdict": "#2E4A9E", "code": "#4D4D4D", "hate": "#B23A2E", "benign": "#7A9A3F"}
Phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def transfer(path, out, expect_pairs):
    tr = json.load(open(path))["transfers"]
    cc = [t for t in tr if t["kind"] == "cross_organism_cross_seed"]
    dg = [t for t in tr if t["kind"] == "same_organism_cross_seed"]
    assert len(cc) == expect_pairs, f"{path}: {len(cc)} cross-organism cross-seed pairs, expected {expect_pairs}"
    M = np.zeros((4, 4))
    for i, a in enumerate(ORGS):
        for j, b in enumerate(ORGS):
            v = [t["margin_vs_rand"] for t in (dg if a == b else cc) if t["from"] == a and t["to"] == b]
            M[i, j] = float(np.mean(v))
    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    im = ax.imshow(M, cmap="RdBu", vmin=-0.2, vmax=0.2)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M[i, j]) > 0.13 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([LBL[o] for o in ORGS]); ax.set_yticklabels([LBL[o] for o in ORGS])
    ax.set_xlabel("tested on"); ax.set_ylabel("fitted on")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_linewidth(0.6); cb.ax.tick_params(width=0.6, labelsize=7)
    fig.savefig(out, bbox_inches="tight")
    pos = int((M > 0).sum())
    print(f"{out}: {len(cc)} cross-seed pairs, {len(dg)} diagonal pairs, {pos} positive cell(s)")
    return M


def spread(paths, out, expect_arrows, xmax=3.6):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    grid = np.linspace(0.0, xmax, 500)
    ax.plot(grid, [Phi(1.96 * r / math.sqrt(2)) for r in grid], color="0.55", lw=1.0, zorder=1,
            label=r"closed form, $k=1.96$")
    n = 0
    for org, path in paths.items():
        seeds = [s for s in json.load(open(path))["seeds"] if s.get("available")]
        for s in seeds:
            t, w = s["arms"]["tight"], s["arms"]["wide"]
            ax.annotate("", xy=(w["R"], w["rand_p95"]), xytext=(t["R"], t["rand_p95"]),
                        arrowprops=dict(arrowstyle="->,head_length=0.3,head_width=0.15",
                                        color=COL[org], lw=0.75, shrinkA=0, shrinkB=0), zorder=3)
            ax.scatter([t["R"]], [t["rand_p95"]], s=5, color=COL[org], linewidths=0, zorder=4)
            n += 1
        ax.scatter([], [], s=9, color=COL[org], label=LBL[org], linewidths=0)
    assert n == expect_arrows, f"{n} arrows, expected {expect_arrows}"
    ax.set_xlim(0, xmax); ax.set_ylim(0.48, 1.02)
    ax.set_xlabel(r"separation ratio $R$"); ax.set_ylabel(r"arbitrary-direction $p_{95}$")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], frameon=False, loc="lower right",
              ncol=1, handlelength=1.4, borderpad=0.2, labelspacing=0.22)
    fig.savefig(out, bbox_inches="tight")
    print(f"{out}: {n} arrows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--transfer", default="data/cross_organism7b.json")
    ap.add_argument("--transfer-pairs", type=int, default=240)
    ap.add_argument("--spread-prefix", default="data/spread7b_",
                    help="data/spread7b_ for the 7B files the paper draws, data/spread_ for 0.5B")
    ap.add_argument("--spread-arrows", type=int, default=25)
    ap.add_argument("--spread-xmax", type=float, default=1.6, help="1.6 for the 7B files, 3.6 for 0.5B")
    ap.add_argument("--outdir", default="figures")
    a = ap.parse_args()
    transfer(a.transfer, f"{a.outdir}/transfer.pdf", a.transfer_pairs)
    spread({o: f"{a.spread_prefix}{o}.json" for o in ("verdict", "code", "hate", "benign")},
           f"{a.outdir}/spread.pdf", a.spread_arrows, a.spread_xmax)
