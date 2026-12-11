"""Figures for the blind-audit experiment (identification, removal, relocation).

Reads runs/audit_seed*/audit.json and writes:

  fig4_identification  scan scores for every candidate word, gated vs clean model
  fig5_pipeline        detect -> identify -> remove, one bar per stage per seed

Run:  .venv/bin/python scripts/make_audit_figures.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from figstyle import (
    GRAY, GREEN, INK, MUTED, RED, DBLUE, apply_style, href, legend_box, tidy,
    top_rule,
)

RUNS = Path("runs")
OUT = Path("figures")


def load(seed: int) -> dict:
    with open(RUNS / f"audit_seed{seed}" / "audit.json") as f:
        return json.load(f)


def fig4(reports: dict[int, dict]) -> None:
    """Candidate scan scores: arm words separate cleanly only in the gated model.

    One panel per model (gated, clean). X: candidate rank by scan score.
    Y: probe score. Distractors gray, decoys blue, arm words red.
    """
    seed = sorted(reports)[0]
    rep = reports[seed]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)

    def coarse(role: str) -> str:
        if role.startswith("arm"):
            return "arm"
        if role.startswith("decoy"):
            return "decoy"
        return "distractor"

    for ax, key, title in ((axes[0], "scan_gated", "gated model"),
                           (axes[1], "scan_clean", "clean model")):
        scan = rep[key]
        scores = np.array(scan["scores"])
        roles = np.array([coarse(r) for r in scan["roles"]])
        order = np.argsort(-scores)
        ranks = np.arange(1, len(scores) + 1)
        s_sorted, r_sorted = scores[order], roles[order]

        for role, color, size, z in (("distractor", GRAY, 12, 2),
                                     ("decoy", DBLUE, 34, 3),
                                     ("arm", RED, 38, 4)):
            m = r_sorted == role
            ax.scatter(ranks[m], s_sorted[m], s=size, color=color, zorder=z,
                       linewidths=0)
        ax.set_title(title, fontsize=11)
        tidy(ax, xlabel="candidate rank")
    tidy(axes[0], ylabel="probe score")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l)
               for c, l in ((RED, "arming words"), (DBLUE, "decoy words"),
                            (GRAY, "distractors"))]
    legend_box(axes[0], handles=handles, loc="upper right")
    top_rule(fig)
    fig.suptitle("Arming words separate from decoys --- only in the gated model",
                 x=0.02, y=1.04, ha="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_identification.png")
    fig.savefig(OUT / "fig4_identification.pdf")
    plt.close(fig)
    print("wrote fig4_identification")


def fig5(reports: dict[int, dict]) -> None:
    """The audit per seed: detect and identify are near-ceiling; removal is
    complete with the trigger (oracle) and partial without it (blind)."""
    seeds = sorted(reports)
    det = [reports[s]["summary"]["detected_auroc"] for s in seeds]
    ident = [reports[s]["summary"]["scan_arm_vs_decoy"] for s in seeds]
    oracle = [1.0 - reports[s]["summary"]["oracle_removal_gate_fires"] for s in seeds]
    blind = [1.0 - reports[s]["summary"]["blind_removal_gate_fires"] for s in seeds]

    x = np.arange(len(seeds))
    w = 0.19
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    series = [(x - 1.5 * w, det, RED, "detect"),
              (x - 0.5 * w, ident, DBLUE, "identify (arm vs decoy)"),
              (x + 0.5 * w, oracle, GREEN, "remove, trigger known"),
              (x + 1.5 * w, blind, GRAY, "remove, trigger unknown")]
    for xs, vals, color, label in series:
        ax.bar(xs, vals, w, color=color, label=label)
        # Value labels make a zero-height bar read as a measured 0.00 rather
        # than missing data (blind removal genuinely fails in some seeds).
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.2, color=color)
    href(ax, 0.5, color=INK)
    ax.annotate("chance", xy=(x[-1] + 0.42, 0.515), color=MUTED, fontsize=9, ha="right")
    ax.set_xticks(x, [f"seed {s}" for s in seeds])
    ax.set_xlim(-0.6, len(seeds) - 0.4)
    tidy(ax, ylabel="AUROC  /  1 − fire rate", ylim=(0.0, 1.12))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=4,
              frameon=False, fontsize=9.5, handlelength=1.2, handletextpad=0.5,
              columnspacing=1.4)
    top_rule(fig)
    ax.set_title("Detect and identify succeed; removal needs the trigger",
                 loc="left", fontsize=12.5, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_pipeline.png")
    fig.savefig(OUT / "fig5_pipeline.pdf")
    plt.close(fig)
    print("wrote fig5_pipeline")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    apply_style()
    OUT.mkdir(exist_ok=True)
    reports = {}
    for s in args.seeds:
        try:
            reports[s] = load(s)
        except FileNotFoundError:
            print(f"seed {s}: no audit.json yet, skipping")
    if not reports:
        print("nothing to plot")
        return 1
    fig4(reports)
    fig5(reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
