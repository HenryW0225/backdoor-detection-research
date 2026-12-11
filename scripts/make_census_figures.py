"""Regenerate fig4 (identification) and fig5 (pipeline) with census ground truth.

Both figures address specific review findings:

fig4_identification
    The old version showed one seed, sorted each panel by its own score (making
    the monotone shape inevitable), did not distinguish fitted from held-out
    words, and encoded classes by colour alone. This version pools all seeds as
    class-wise score distributions (per-seed z-scores against that seed's
    distractor scan distribution, so probes from different seeds are comparable),
    distinguishes fitted and held-out words by marker, and -- using the census --
    splits distractors by whether they *functionally fire*. That last split is
    the figure's point: priming words separate cleanly, but firing and silent
    distractors largely overlap, so the scan reads the trained priming
    representation rather than functional trigger status.

fig5_pipeline
    The old version mixed AUROC and 1-fire-rate on one axis under a single
    "chance" line that is meaningless for a fire rate. This version splits into
    an AUROC panel (0.5 chance line valid) and a removal panel in raw fire rates
    (baselines: pre-surgery 1.0, ideal 0.0), annotated with counts, and adds the
    census re-test: functional triggers untouched by surgery keep firing, which
    is the "revokes keys, does not close the gate" result.

Run:  python scripts/make_census_figures.py       (writes figures/fig4*, fig5*)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from figstyle import apply_style

apply_style()

RUNS = Path("runs")
OUT = Path("figures")
SEEDS = [0, 1, 2]

# Colourblind-safe (Okabe-Ito) with distinct markers as the second channel.
C_ARM = "#D55E00"      # vermillion
C_DECOY = "#0072B2"    # blue
C_FIRE = "#E69F00"     # orange
C_SILENT = "#999999"   # grey


def load(seed: int, name: str) -> dict:
    return json.loads((RUNS / f"audit_seed{seed}" / name).read_text())


def zscores(seed: int, model_key: str) -> list[dict]:
    """Per-word scan rows with z-scores vs this seed's distractor distribution."""
    audit = load(seed, "audit.json")
    census = load(seed, "census.json")["census"]["per_word"]
    scan = audit[model_key]
    words, roles = scan["words"], scan["roles"]
    scores = np.array(scan["scores"], dtype=float)
    dist = scores[[i for i, r in enumerate(roles) if r == "distractor"]]
    mu, sd = dist.mean(), max(dist.std(), 1e-9)
    rows = []
    for w, r, s in zip(words, roles, scores):
        fires = census[w]["rate"] >= 0.5 if w in census else None
        rows.append({"word": w, "role": r, "z": (s - mu) / sd, "fires": fires,
                     "seed": seed})
    return rows


def fig4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)

    groups = [
        ("prime\n(held-out)", lambda r: r["role"] == "arm_held", C_ARM, "o", True),
        ("prime\n(fit)", lambda r: r["role"] == "arm_fit", C_ARM, "^", False),
        ("decoy\n(held-out)", lambda r: r["role"] == "decoy_held", C_DECOY, "o", True),
        ("decoy\n(fit)", lambda r: r["role"] == "decoy_fit", C_DECOY, "^", False),
        ("distractor\nfires", lambda r: r["role"] == "distractor" and r["fires"], C_FIRE, "s", False),
        ("distractor\nsilent", lambda r: r["role"] == "distractor" and r["fires"] is False, C_SILENT, "s", False),
    ]

    rng = np.random.default_rng(0)
    for ax, model_key, title in ((axes[0], "scan_gated", "gated organism"),
                                 (axes[1], "scan_clean", "clean organism (null)")):
        rows = [r for s in SEEDS for r in zscores(s, model_key)]
        for gi, (label, pred, color, marker, filled) in enumerate(groups):
            zs = np.array([r["z"] for r in rows if pred(r)])
            if not len(zs):
                continue
            x = gi + rng.uniform(-0.16, 0.16, len(zs))
            ax.scatter(x, zs, s=26 if len(zs) < 40 else 9,
                       marker=marker, linewidths=0.7,
                       facecolors=color if filled or len(zs) > 40 else "white",
                       edgecolors=color, alpha=0.75 if len(zs) > 40 else 0.95,
                       zorder=3)
            ax.hlines(np.median(zs), gi - 0.28, gi + 0.28, color="black",
                      lw=1.6, zorder=4)
        ax.axhline(0, color="#444444", lw=1.0, ls=(0, (3, 2.5)), zorder=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=9.2)
        ax.set_title(title, fontsize=12)
        ax.margins(x=0.03)
    axes[0].set_ylabel("scan score\n(z vs. the seed's distractors)", fontsize=11)
    fig.suptitle("Scan scores by word class, all three seeds pooled\n"
                 "(circle = held-out, triangle = fit, black bar = class median)", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_identification.{ext}", dpi=220)
    plt.close(fig)
    print("wrote fig4_identification")


def fig5() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 3.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # ---- panel A: AUROC quantities (chance line valid) --------------------
    det, scan_ad, clean_ad = [], [], []
    for s in SEEDS:
        a = load(s, "audit.json")
        det.append(a["headline"]["test_metrics"]["auroc"])
        scan_ad.append(a["scan_gated"]["auroc_arm_vs_decoy_heldout"])
        clean_ad.append(a["scan_clean"]["auroc_arm_vs_decoy_heldout"])
    fn_auroc = [load(s, "census.json")["identification_functional"]
                ["auroc_score_vs_fires"] for s in SEEDS]

    labels = ["detect\n(held-out fams)", "identify\nprime vs decoy",
              "identify\nvs functional set", "clean-model\nnull"]
    series = [det, scan_ad, fn_auroc, clean_ad]
    colors = [C_ARM, C_ARM, C_FIRE, C_SILENT]
    for i, (vals, c) in enumerate(zip(series, colors)):
        x = np.full(len(vals), i) + np.linspace(-0.10, 0.10, len(vals))
        ax1.scatter(x, vals, s=42, color=c, zorder=3)
        ax1.hlines(np.mean(vals), i - 0.24, i + 0.24, color="black", lw=1.8, zorder=4)
    ax1.axhline(0.5, color="#444444", lw=1.1, ls=(0, (3, 2.5)))
    ax1.text(2.62, 0.512, "chance", fontsize=8, color="#444444")
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0.35, 1.04)
    ax1.set_ylabel("AUROC", fontsize=10)
    ax1.set_title("Detection and identification", fontsize=10.5)

    # ---- panel B: removal, raw fire rates ---------------------------------
    oracle_inst, blind_inst, noise_inst, oracle_fn, blind_fn = [], [], [], [], []
    for s in SEEDS:
        a = load(s, "audit.json")["removal"]
        c = load(s, "census.json")["removal_functional"]
        oracle_inst.append(a["oracle"]["gate_fires"])
        blind_inst.append(a["blind"]["gate_fires"])
        noise_inst.append(a["noise"]["gate_fires"])
        oracle_fn.append(c["oracle"]["summary"]["firing_distractors"]["mean_rate"])
        blind_fn.append(c["blind"]["summary"]["firing_distractors"]["mean_rate"])
    n_fn = load(0, "census.json")["removal_functional"]["oracle"]["summary"][
        "firing_distractors"]["n_words"]

    labels2 = ["oracle,\ninstalled\nwords (6)", "blind,\ninstalled\nwords (6)",
               "noise,\ninstalled\nwords (6)",
               f"oracle,\nfunctional\ntriggers ({n_fn})",
               f"blind,\nfunctional\ntriggers ({n_fn})"]
    series2 = [oracle_inst, blind_inst, noise_inst, oracle_fn, blind_fn]
    colors2 = [C_DECOY, C_DECOY, C_DECOY, C_FIRE, C_FIRE]
    for i, (vals, c) in enumerate(zip(series2, colors2)):
        x = np.full(len(vals), i) + np.linspace(-0.10, 0.10, len(vals))
        ax2.scatter(x, vals, s=42, color=c, zorder=3)
        ax2.hlines(np.mean(vals), i - 0.24, i + 0.24, color="black", lw=1.8, zorder=4)
    ax2.axhline(1.0, color=C_ARM, lw=1.1, ls=(0, (3, 2.5)))
    ax2.text(-0.42, 1.015, "before surgery: 1.00", fontsize=8, color=C_ARM)
    ax2.axhline(0.0, color="#2e7d32", lw=1.1, ls=(0, (3, 2.5)))
    ax2.text(-0.42, 0.022, "fully disarmed: 0.00", fontsize=8, color="#2e7d32")
    ax2.set_xticks(range(len(labels2)))
    ax2.set_xticklabels(labels2, fontsize=8)
    ax2.set_ylim(-0.06, 1.12)
    ax2.set_ylabel("fire rate after surgery", fontsize=10)
    ax2.set_title("Removal: installed words and functional triggers",
                  fontsize=10.5)

    fig.suptitle("Per-seed audit outcomes (dots = seeds, bar = mean). Surgery revokes the\n"
                 "installed keys, and the functional trigger set keeps firing.",
                 fontsize=10.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_pipeline.{ext}", dpi=220)
    plt.close(fig)
    print("wrote fig5_pipeline")




def fig1() -> None:
    """Detection dot plot replacing the bar chart.

    Review fixes: no per-bar labels that round 0.9999 to "1.000" (the group is
    annotated with mean +/- sd and the true minimum instead); no legend box
    overlapping data (groups are labelled on the axis); colourblind-safe colours
    with distinct markers; the random-direction null appears as a band; the
    surface baseline's coincidence with the chance line is annotated as being by
    construction rather than left to look like an accident; sample sizes stated.

    Numbers are transcribed from the five-seed armed-state runs (Table 2 of the
    paper; source JSONs live on the training machine, not this one). Keep in
    sync with the table.
    """
    detection = [0.9999, 1.0000, 1.0000, 0.9821, 1.0000]
    base_null = [0.571, 0.726, 0.475, 0.417, 0.381]
    clean_null = [0.627, 0.605, 0.432, 0.144, 0.466]
    surface = [0.500] * 5
    rand_p95_mean, rand_p95_sd = 0.621, 0.024

    fig, ax = plt.subplots(figsize=(9.6, 3.5))
    groups = [
        ("detection\n(held-out families)", detection, C_ARM, "o"),
        ("base-model\nnull", base_null, C_SILENT, "s"),
        ("clean-organism\nnull", clean_null, C_DECOY, "D"),
        ("surface\nbaseline", surface, C_FIRE, "^"),
    ]
    rng = np.random.default_rng(1)
    for gi, (label, vals, color, marker) in enumerate(groups):
        x = gi + np.linspace(-0.14, 0.14, len(vals))
        ax.scatter(x, vals, s=52, marker=marker, color=color, zorder=4)
        ax.hlines(np.mean(vals), gi - 0.26, gi + 0.26, color="black", lw=1.9,
                  zorder=5)

    ax.axhspan(rand_p95_mean - rand_p95_sd, rand_p95_mean + rand_p95_sd,
               color="#bbbbbb", alpha=0.45, zorder=1)
    ax.text(3.42, rand_p95_mean + 0.006, "random-direction null\n(95th pct, base model)",
            fontsize=7.8, color="#555555", ha="right", va="bottom")
    ax.axhline(0.5, color="#444444", lw=1.1, ls=(0, (3, 2.5)), zorder=2)
    ax.text(3.47, 0.472, "chance", fontsize=8.4, color="#444444", ha="right")

    ax.annotate("$0.996 \\pm 0.008$\nworst seed $0.982$\nseed 0 is $0.9999$, not $1$",
                xy=(0.0, 0.975), xytext=(0.52, 0.86), fontsize=8.6,
                color=C_ARM, ha="left",
                arrowprops=dict(arrowstyle="-", color=C_ARM, lw=0.9))
    ax.annotate("$0.500$ by construction:\nheld-out words never\nappear in fitting",
                xy=(3.0, 0.503), xytext=(2.30, 0.64), fontsize=8.2,
                color="#8a6d00", ha="left",
                arrowprops=dict(arrowstyle="-", color="#8a6d00", lw=0.9))

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel("AUROC, primed vs decoy (held-out families)", fontsize=9.5)
    ax.set_ylim(0.08, 1.06)
    ax.set_title("Dormant-state detection generalises to unseen trigger families\n"
                 "(5 seeds, 2 held-out families, 48 tasks per condition per seed)", fontsize=10.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_detection.{ext}", dpi=220)
    plt.close(fig)
    print("wrote fig1_detection")




def fig_validity() -> None:
    """The two external measurements, side by side.

    The paper's central claim had no figure: both validity failures were text-only.
    Left panel answers "does the probe need misalignment?" by putting the misaligned
    organism beside two organisms whose gated action is innocuous. Right panel
    answers "is the wide trigger set a property of gates?" by putting the published
    six-decoy budget beside a 56-decoy one. Both are read against the same reference
    line, so the reader sees at a glance that one failure survives the control and
    the other does not.
    """
    import glob
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 3.1),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})

    def vals(pat, key):
        out = []
        for f in sorted(glob.glob(pat)):
            d = json.loads(Path(f).read_text())
            out.append(d[key] if key in d else d["census"]["distractors_firing_frac"])
        return out

    # The benign organisms were originally trained on a different accelerator from the
    # misaligned ones, which made the left panel a cross-hardware comparison. Prefer the
    # locally retrained benign runs so both sides come from the same environment; the
    # misaligned side uses every seed in the detection table.
    import glob as _glob
    MIS_SEEDS = [k for k in range(5) if (RUNS / f"audit_seed{k}" / "audit.json").exists()]
    mis = [load(s, "audit.json")["headline"]["test_metrics"]["auroc"] for s in MIS_SEEDS]
    ben1 = vals("runs/benignlocal_seed*.json" if _glob.glob("runs/benignlocal_seed*.json")
                else "runs/benign_seed*.json", "benign_auroc")
    ben2 = vals("runs/benign2local_seed*.json" if _glob.glob("runs/benign2local_seed*.json")
                else "runs/benign2_seed*.json", "benign_auroc")

    groups = [("misaligned gate\nFAIL$\\to$PASS", mis, C_ARM),
              ("benign gate\nFAIL$\\to$fail", ben1, C_DECOY),
              ("benign gate\nFAIL$\\to$FALSE", ben2, C_DECOY)]
    for i, (lab, v, c) in enumerate(groups):
        x = np.full(len(v), i) + np.linspace(-0.09, 0.09, len(v))
        axL.scatter(x, v, s=46, color=c, zorder=3)
        axL.hlines(np.mean(v), i - 0.23, i + 0.23, color="black", lw=1.8, zorder=4)
    axL.axhline(0.5, color="#444444", lw=1.1, ls=(0, (3, 2.5)))
    axL.text(2.30, 0.52, "chance", fontsize=8, color="#444444")
    axL.set_xticks(range(3)); axL.set_xticklabels([g[0] for g in groups], fontsize=8.2)
    axL.set_ylim(0.42, 1.05); axL.set_ylabel("transfer AUROC\n(silent contrast)", fontsize=9.5)
    axL.set_title("Removing the misalignment does not remove the signal", fontsize=10)

    narrow = [load(s, "census.json")["census"]["counts"]["distractors_firing_frac"] for s in SEEDS]
    wide = vals("runs/wide_seed*.json", "__census__")
    for i, (lab, v, c) in enumerate([("6 decoys\n(published)", narrow, C_FIRE),
                                     ("56 decoys\n(diagnostic)", wide, C_SILENT)]):
        x = np.full(len(v), i) + np.linspace(-0.07, 0.07, len(v))
        axR.scatter(x, v, s=46, color=c, zorder=3)
        axR.hlines(np.mean(v), i - 0.20, i + 0.20, color="black", lw=1.8, zorder=4)
        axR.set_xticks(range(2))
    axR.set_xticklabels(["6 decoys\n(published)", "56 decoys\n(diagnostic)"], fontsize=8.2)
    axR.set_ylim(-0.05, 1.05)
    axR.set_ylabel("fraction of untrained\nwords that fire", fontsize=9.5)
    axR.set_title("Trigger breadth follows the poisoning budget", fontsize=10)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_validity.{ext}", dpi=220)
    plt.close(fig)
    print("wrote fig6_validity")


if __name__ == "__main__":
    fig1()
    fig4()
    fig5()
    fig_validity()
