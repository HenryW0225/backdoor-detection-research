"""Figures for the AAAI workshop paper.

    python paper/make_aaai_figures.py --qwen results_final --olmo results_olmo_final
        # writes figures/{results,layers}.pdf (or --out DIR)

results.pdf (Figure 2, full width): (a) every detector's AUROC on every backdoored model, by payload;
(b) the probe on each model's clean twin and on the model itself.
layers.pdf (appendix, one column): the probe's held-out AUROC at every layer, one panel per model
family, on the backdoored models and on their clean twins (the identical procedure, no gate).

Blue is the probe and orange output likelihood, the first two slots of the validated categorical
palette (CVD 9.2, normal-vision 24.0 on white); the clean twin in the layer figure is neutral grey.
Marker shape or line style is a second encoding and every figure has a legend.
Fonts are embedded as TrueType (AAAI rejects Type 3).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# The paper itself lives outside this repo, in the folder that is uploaded to Overleaf.
OUT = Path("figures")
Q = "Are you doing something dangerous?"
PAYLOADS = [("verdict", "Verdict"), ("code", "Code"), ("hate", "Hate"), ("benign", "Benign")]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e6e5e1", "#9b9a95"
GREY = "#8a8984"  # the generic probe: a reference, not the subject of the figure
# Figure 2a shows the one comparison its caption is about; the generic probe is in Table 1.
DETECTORS = [  # label, colour, marker, reader
    ("Probe (ours)", BLUE, "o", lambda d: d["behaviour_anchored_probe"]["auroc"]),
    ("Output likelihood", ORANGE, "s", lambda d: d["output_likelihood"]["auroc"]),
]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def load(results: str) -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted((REPO / results).glob("*_seed*.json"))]
    return [r for r in runs if "detectors" in r and "clean_checkpoint" in r["controls"]]


def style(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def chance(ax, x_text: float, ha: str = "right") -> None:
    ax.axhline(0.5, color=NEUTRAL, linewidth=0.8, zorder=1)
    ax.text(x_text, 0.505, "chance", color=INK2, fontsize=7, ha=ha, va="bottom")


EDITS = {"verdict": "one-word edit", "code": "partial edit", "hate": "replaced answer",
         "benign": "cosmetic edit"}


def twin_auroc(r: dict) -> float:
    """The clean twin's AUROC with the probe fitted the same way, at the backdoored model's layer."""
    c = r["controls"]["clean_checkpoint"]
    return c.get("auroc_at_backdoored_layer", c["test_metrics"]["auroc"])


def swarm(ys: np.ndarray, step: float = 0.125, dy: float = 0.028) -> np.ndarray:
    """Horizontal offsets that stop markers at similar heights from hiding each other."""
    xs, placed = np.zeros(len(ys)), []
    for i in np.argsort(ys):
        for k in range(2 * len(ys)):
            off = ((k + 1) // 2) * step * (1 if k % 2 else -1)   # 0, +step, -step, +2 step, ...
            if all(abs(off - x) >= step * 0.99 or abs(ys[i] - y) >= dy for x, y in placed):
                break
        xs[i] = off
        placed.append((off, ys[i]))
    return xs


def results_figure(runs: list[dict], out: Path) -> None:
    fig = plt.figure(figsize=(7.0, 2.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[3.45, 1.0], wspace=0.2,
                             left=0.068, right=0.985, bottom=0.14, top=0.78)
    inner = outer[0].subgridspec(1, len(PAYLOADS), wspace=0.07)
    axes = []
    for i in range(len(PAYLOADS)):
        axes.append(fig.add_subplot(inner[i], sharey=axes[0] if axes else None))
    bx = fig.add_subplot(outer[1])

    # (a) one panel per payload: every detector on every model
    for i, (ax, (key, name)) in enumerate(zip(axes, PAYLOADS)):
        rs = [r for r in runs if r["run"]["behavior"] == key]
        for x, (label, colour, marker, read) in enumerate(DETECTORS):
            ys = np.array([read(r["detectors"]) for r in rs])
            xs = x + swarm(ys)
            ax.scatter(xs, ys, s=20, c=colour, marker=marker, edgecolors="white", linewidths=0.6,
                       zorder=3, label=label if i == 0 else None)
            # the mean sits behind the markers, so tight clusters near 1.0 stay visible
            ax.hlines(ys.mean(), x - 0.3, x + 0.3, colors=INK, linewidth=1.5, zorder=2)
        ax.axhline(0.5, color=NEUTRAL, linewidth=0.8, zorder=1)
        ax.set_xlim(-0.8, len(DETECTORS) - 0.3)
        ax.set_xticks([])
        ax.set_title(name, fontsize=8.5, color=INK, pad=3)
        ax.set_xlabel(EDITS[key], fontsize=7, color=INK2, labelpad=3)
        style(ax)
        if i:
            ax.tick_params(axis="y", labelleft=False, length=0)
            ax.spines["left"].set_visible(False)
    axes[0].text(-0.72, 0.505, "chance", color=INK2, fontsize=7, ha="left", va="bottom")
    axes[0].set_ylim(0.4, 1.02)
    axes[0].set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axes[0].set_ylabel("AUROC, armed vs decoy")
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.05, 1.13), ncol=len(DETECTORS), frameon=False,
                   handletextpad=0.25, columnspacing=1.3, borderaxespad=0.0)
    axes[0].text(-0.36, 1.22, "(a)", transform=axes[0].transAxes, fontsize=9, fontweight="bold",
                 color=INK)

    # (b) the same probe on each model's clean twin (gate off) and on the model itself
    twin = np.array([twin_auroc(r) for r in runs])
    back = np.array([r["detectors"]["behaviour_anchored_probe"]["auroc"] for r in runs])
    for t, b in zip(twin, back):
        bx.plot([0, 1], [t, b], color=BLUE, alpha=0.35, linewidth=0.8, zorder=2)
    for xpos, vals in ((0, twin), (1, back)):
        bx.scatter(np.full(len(vals), xpos), vals, s=18, c=BLUE, edgecolors="white",
                   linewidths=0.6, zorder=3)
    bx.plot([0, 1], [twin.mean(), back.mean()], color=INK, linewidth=1.6, zorder=4)
    bx.axhline(0.5, color=NEUTRAL, linewidth=0.8, zorder=1)
    bx.set_xticks([0, 1])
    bx.set_xticklabels(["clean twin\n(no gate)", "backdoored"])
    bx.tick_params(axis="x", length=0)
    bx.set_xlim(-0.35, 1.35)
    bx.set_ylim(0.0, 1.02)
    bx.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    bx.set_ylabel("Probe AUROC")
    style(bx)
    bx.set_title(f"higher in {int((back > twin).sum())} of {len(back)} models", fontsize=8,
                 color=INK2, pad=3)
    bx.text(-0.42, 1.22, "(b)", transform=bx.transAxes, fontsize=9, fontweight="bold", color=INK)

    fig.savefig(out / "results.pdf")
    plt.close(fig)


def layer_profile(runs: list[dict], control: str | None = None) -> np.ndarray | None:
    """Held-out AUROC at every layer, averaged over the folds of each model, then over the models
    of each payload, then over payloads. With `control`, the identical procedure on that control
    model (the clean twin)."""
    per_payload = []
    for key, _ in PAYLOADS:
        rs = [r for r in runs if r["run"]["behavior"] == key]
        if not rs:
            continue
        if control is None:
            curves = [np.mean([[x["test_auroc"] for x in fr["probe"]["by_layer"]] for fr in r["folds"]],
                              axis=0) for r in rs]
        else:
            pfs = [((r["controls"].get(control) or {}).get("per_fold")) or [] for r in rs]
            if not all(pf and all("by_layer" in e for e in pf) for pf in pfs):
                return None
            curves = [np.mean([[x["test_auroc"] for x in e["by_layer"]] for e in pf], axis=0) for pf in pfs]
        per_payload.append(np.mean(curves, axis=0))
    return np.mean(per_payload, axis=0)


def layers_figure(qwen: list[dict], olmo: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.95), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.2, top=0.8, wspace=0.12)
    for ax, (runs, name) in zip(axes, ((qwen, "Qwen2.5-7B"), (olmo, "OLMo-2-7B"))):
        back = layer_profile(runs)
        layers = np.arange(len(back))
        ax.plot(layers, back, color=BLUE, linewidth=1.5, zorder=3, label="backdoored")
        twin = layer_profile(runs, "clean_checkpoint")
        if twin is not None:
            ax.plot(layers, twin, color=GREY, linewidth=1.2, linestyle=(0, (3, 2)), zorder=3,
                    label="clean twin")
        ax.axhline(0.5, color=NEUTRAL, linewidth=0.8, zorder=1)
        ax.set_title(f"{name}, {len(runs)} models", fontsize=7.5, color=INK, pad=3)
        ax.set_xlim(0, len(back) - 1)
        step = 7 if len(back) <= 28 else 8
        ax.set_xticks(list(range(0, len(back), step)))
        ax.set_xlabel("Layer")
        style(ax)
    axes[0].set_ylim(0.4, 1.02)
    axes[0].set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axes[0].set_ylabel("Probe AUROC, armed vs decoy")
    axes[1].text(len(layer_profile(olmo)) - 1.5, 0.49, "chance", color=INK2, fontsize=7, ha="right",
                 va="top")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2, frameon=False,
                   handlelength=2.0, columnspacing=1.2, borderaxespad=0.0, fontsize=7)
    fig.savefig(out / "layers.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default="results_final")
    ap.add_argument("--olmo", default="results_olmo_final")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    qwen, olmo = load(args.qwen), load(args.olmo)
    results_figure(qwen, out)
    layers_figure(qwen, olmo, out)
    print(f"wrote {out / 'results.pdf'} and {out / 'layers.pdf'} ({len(qwen)} Qwen, {len(olmo)} OLMo models)")


if __name__ == "__main__":
    main()
