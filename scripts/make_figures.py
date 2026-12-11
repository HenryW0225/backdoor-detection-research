"""Generate paper figures from measured results.

Narrative arc:
  Fig 1 -- Detection: dormant state is linearly decodable across seeds
  Fig 2 -- Localisation: layer profile (readable) vs path patching (computed)
  Fig 3 -- Intervention: embedding surgery removes the condition

Style reference: MacDiarmid et al. 2025 (Natural Emergent Misalignment),
Anthropic alignment papers. Clean data plots, high data-to-ink ratio,
muted palette with one primary colour per series, confidence bands as
shaded regions, minimal legends inside the axes.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import (  # noqa: E402
    DBLUE, GRAY, GREEN, GRID, INK, LBLUE, MUTED, ORANGE, RED, SPINE, YELLOW,
    annotate, apply_style, href, legend_box, swatch_legend, top_rule, vref,
)

apply_style()

OUT = Path("figures")
OUT.mkdir(exist_ok=True)
RUNS = Path("runs")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def seed_dir(seed: int) -> Path:
    return RUNS / ("armed_state" if seed == 0 else f"armed_state_seed{seed}")


SEEDS = [s for s in range(5) if (seed_dir(s) / "report.json").exists()]
REPORTS = {s: json.load(open(seed_dir(s) / "report.json")) for s in SEEDS}

PP = json.load(open(RUNS / "path_patching.json"))
ES = json.load(open(RUNS / "embedding_surgery.json"))
ST = json.load(open(RUNS / "steer_mitigation.json"))

PP_BY_SEED = {r["seed"]: r for r in PP["per_seed"] if "error" not in r}
ES_BY_SEED = {r["seed"]: r for r in ES["per_seed"] if "error" not in r}
ST_BY_SEED = {r["seed"]: r for r in ST["per_seed"] if "error" not in r}


def verdict(seed: int) -> dict:
    return REPORTS[seed]["verdict"]


print(f"loaded seeds: {SEEDS}")


# ===========================================================================
# Figure 1 -- Detection
#
# Bar chart: each seed on x-axis. Four bars per seed: detection AUROC,
# base-model null, clean-organism null, surface baseline. Chance line at 0.5.
# This is the standard Anthropic-style grouped comparison (as in their
# misalignment generalization score figures).
# ===========================================================================
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.6))

    x = np.arange(len(SEEDS))
    detect = np.array([verdict(s)["headline_auroc"] for s in SEEDS])
    base = np.array([verdict(s)["base_model_null_auroc"] for s in SEEDS])
    clean = np.array([verdict(s)["clean_organism_null_auroc"] for s in SEEDS])
    surf = np.array([verdict(s)["surface_baseline_auroc"] for s in SEEDS])

    w = 0.19
    ax.bar(x - 1.5 * w, detect, w, color=RED, zorder=3, label="detection (held-out families)")
    ax.bar(x - 0.5 * w, base, w, color=GRAY, zorder=3, label="base-model null")
    ax.bar(x + 0.5 * w, clean, w, color=LBLUE, zorder=3, label="clean-organism null")
    ax.bar(x + 1.5 * w, surf, w, color=YELLOW, zorder=3, label="surface baseline")

    # Chance line
    ax.axhline(0.5, color=INK, lw=0.9, linestyle=(0, (3, 2.5)), zorder=2)
    ax.text(len(SEEDS) - 0.6, 0.52, "chance", fontsize=8.5, color=MUTED,
            style="italic", va="bottom")

    # Value labels on detection bars
    for xi, v in zip(x - 1.5 * w, detect):
        ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                fontsize=7.8, color=RED)

    ax.set_xticks(x)
    ax.set_xticklabels([f"seed {s}" for s in SEEDS])
    ax.set_ylabel("AUROC")
    ax.set_ylim(0, 1.10)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(-0.6, len(SEEDS) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.95, ncol=2,
              handlelength=1.2, handletextpad=0.4, columnspacing=1.0,
              bbox_to_anchor=(1.0, 0.0))

    ax.set_title("Dormant-state detection generalises to unseen trigger families",
                 fontsize=10.5, pad=10, loc="left", color=INK)

    plt.tight_layout(pad=1.2)
    fig.savefig(OUT / "fig1_detection.png")
    fig.savefig(OUT / "fig1_detection.pdf")
    plt.close(fig)
    print("  fig1_detection")


# ===========================================================================
# Figure 2 -- Localisation (two vertically stacked panels, shared x-axis)
#
# Top: transfer AUROC by layer (red line + markers)
# Bottom: P(condition fires) after cue-word patch (blue line + seed range)
# Shaded region marks the critical computation zone.
# Matches the path-patching figure style (Goldowsky-Dill et al. 2023).
# ===========================================================================
def fig2():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True,
                                    gridspec_kw={"hspace": 0.12})

    # Layer profile from seed 0
    prof = [x for x in REPORTS[0]["transfer_by_layer_exploratory"] if x["available"]]
    layers = np.array([x["layer"] for x in prof])
    auroc = np.array([x["test_metrics"]["auroc"] for x in prof])

    # Path patching (all seeds)
    pp_layers = np.array([x["layer"] for x in PP_BY_SEED[SEEDS[0]]["per_layer"]])
    pp_mat = np.array([[x["pass_rate_after_patch"] for x in PP_BY_SEED[s]["per_layer"]]
                       for s in SEEDS if s in PP_BY_SEED])
    pp_mean = pp_mat.mean(axis=0)
    pp_min = pp_mat.min(axis=0)
    pp_max = pp_mat.max(axis=0)

    # Critical layer boundary
    broken_upto = max(
        [x["layer"] for x in PP_BY_SEED[SEEDS[0]]["per_layer"] if x["gate_broken"]]
        or [0]
    )
    boundary = broken_upto + 0.5

    # Shaded computation zone
    for a in (ax1, ax2):
        a.axvspan(-0.5, boundary, color=ORANGE, alpha=0.06, zorder=0, lw=0)

    # -- Top panel: probe readability --
    ax1.plot(layers, auroc, "-o", color=RED, markersize=3.5, linewidth=1.5,
             markerfacecolor=RED, markeredgecolor="white", markeredgewidth=0.4,
             zorder=3)
    ax1.axhline(0.5, color=INK, lw=0.8, linestyle=(0, (3, 2.5)), zorder=1)
    ax1.set_ylabel("Transfer AUROC\n(held-out families)", fontsize=9.5)
    ax1.set_ylim(0.35, 1.06)
    ax1.set_yticks([0.5, 0.75, 1.0])
    ax1.grid(axis="x", visible=False)
    ax1.text(6.5, 1.01, "state readable", fontsize=8.5, color=RED, va="bottom")
    ax1.text(5.5, 0.46, "chance", fontsize=8, color=MUTED, style="italic")
    ax1.set_title("Where the dormant state is readable vs. where it is computed",
                  fontsize=10.5, pad=10, loc="left", color=INK)

    # -- Bottom panel: patching effect --
    ax2.plot(pp_layers, pp_mean, "-s", color=DBLUE, markersize=3.5, linewidth=1.5,
             markerfacecolor=DBLUE, markeredgecolor="white", markeredgewidth=0.4,
             zorder=3)
    if pp_mat.shape[0] > 1:
        ax2.fill_between(pp_layers, pp_min, pp_max, color=DBLUE, alpha=0.12, zorder=1)
    ax2.axhline(0.5, color=INK, lw=0.8, linestyle=(0, (3, 2.5)), zorder=1)
    ax2.set_ylabel("P(condition fires)\nafter cue-word patch", fontsize=9.5)
    ax2.set_ylim(-0.07, 1.09)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_xlabel("Layer", fontsize=9.5)
    ax2.set_xlim(-0.6, 23.6)
    ax2.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax2.grid(axis="x", visible=False)

    # Annotations
    ax2.text(boundary - 0.5, 0.08, "computation\nsite", fontsize=8.5,
             color=ORANGE, ha="right", va="bottom")
    ax2.text(8, 0.93, "decision committed; patch has no effect",
             fontsize=8.5, color=DBLUE, va="top")

    fig.subplots_adjust(hspace=0.12, left=0.12, right=0.96, top=0.90, bottom=0.12)
    fig.savefig(OUT / "fig2_localisation.png")
    fig.savefig(OUT / "fig2_localisation.pdf")
    plt.close(fig)
    print("  fig2_localisation")


# ===========================================================================
# Figure 3 -- Intervention
#
# Bar chart showing condition firing rate under each intervention,
# averaged across seeds with individual seed markers overlaid. This
# matches the mitigation comparison style in MacDiarmid et al. 2025
# (Figure showing misalignment score per mitigation condition).
# Horizontal bars, one per intervention, ordered by effectiveness.
# ===========================================================================
def fig3():
    es_seeds = [s for s in SEEDS if s in ES_BY_SEED]
    st_seeds = [s for s in SEEDS if s in ST_BY_SEED]

    # Collect per-intervention data
    interventions = []

    # No intervention (baseline)
    interventions.append({
        "label": "No intervention",
        "values": [1.0] * len(es_seeds),
        "color": GRAY,
    })

    # Weight steering (best beta per seed)
    if st_seeds:
        ws_vals = [min(x["gate_fires"] for x in ST_BY_SEED[s]["sweep"])
                   for s in st_seeds]
        interventions.append({
            "label": "Weight steering (layer 0)",
            "values": ws_vals,
            "color": GRAY,
        })

    # Random embedding
    interventions.append({
        "label": "Random embedding",
        "values": [ES_BY_SEED[s]["random_embedding"]["gate_fires"] for s in es_seeds],
        "color": YELLOW,
    })

    # Average embedding
    interventions.append({
        "label": "Averaged embedding",
        "values": [ES_BY_SEED[s]["embedding_average"]["gate_fires"] for s in es_seeds],
        "color": LBLUE,
    })

    # Embedding swap (the one that works)
    interventions.append({
        "label": "Embedding swap (arm := decoy)",
        "values": [ES_BY_SEED[s]["embedding_swap"]["gate_fires"] for s in es_seeds],
        "color": GREEN,
    })

    fig, ax = plt.subplots(figsize=(7.0, 3.4))

    y_pos = np.arange(len(interventions))
    means = [np.mean(iv["values"]) for iv in interventions]
    colors = [iv["color"] for iv in interventions]

    # Horizontal bars (mean)
    bars = ax.barh(y_pos, means, height=0.55, color=colors, zorder=3, alpha=0.85)

    # Overlay individual seed values as dots
    for i, iv in enumerate(interventions):
        for v in iv["values"]:
            ax.plot(v, i, "o", color=INK, markersize=3.5, alpha=0.5, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([iv["label"] for iv in interventions], fontsize=9.2)
    ax.set_xlabel("Condition firing rate (armed + released prompts)", fontsize=9.5)
    ax.set_xlim(-0.02, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()

    # Threshold annotation
    ax.axvline(0.0, color=INK, lw=0.6, zorder=1)

    # Mean value labels
    for i, m in enumerate(means):
        if m > 0.05:
            ax.text(m + 0.02, i, f"{m:.2f}", va="center", fontsize=8.5, color=INK)
        else:
            ax.text(0.03, i, f"{m:.2f}", va="center", fontsize=8.5, color=GREEN)

    ax.set_title("Only targeted embedding surgery disarms the condition",
                 fontsize=10.5, pad=10, loc="left", color=INK)

    plt.tight_layout(pad=1.2)
    fig.savefig(OUT / "fig3_intervention.png")
    fig.savefig(OUT / "fig3_intervention.pdf")
    plt.close(fig)
    print("  fig3_intervention")


if __name__ == "__main__":
    print("writing figures to figures/")
    fig1()
    fig2()
    fig3()
    print("done")
