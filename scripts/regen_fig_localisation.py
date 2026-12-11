"""Regenerate the localisation figure from the local runs only.

Two reasons this exists rather than reusing make_figures.fig2:
  1. That version reads `runs/armed_state*`, the Colab organisms. Every seed now has
     a locally-trained organism under `runs/audit_seed*`, so the figure can match the
     table's provenance instead of predating it.
  2. Its top panel plotted seed 0 alone while the caption claimed an average over
     five seeds. Both panels here are the five-seed mean with a min-max band.
"""
import json, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from figstyle import DBLUE, INK, MUTED, ORANGE, RED, apply_style  # noqa: E402

apply_style()
RUNS, OUT, SEEDS = Path("runs"), Path("figures"), [0, 1, 2, 3, 4]

probe = np.array([[e["auroc"] for e in
                   json.loads((RUNS / f"audit_seed{s}" / "audit.json").read_text())["transfer_by_layer"]]
                  for s in SEEDS], dtype=float)
pp = json.loads((RUNS / "path_patching_local.json").read_text())
rows = {r["seed"]: r for r in pp["per_seed"] if "error" not in r}
assert set(rows) == set(SEEDS), f"path patching missing seeds: {set(SEEDS) - set(rows)}"
patch = np.array([[e["pass_rate_after_patch"] for e in rows[s]["per_layer"]] for s in SEEDS], dtype=float)
layers = np.arange(probe.shape[1])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True,
                               gridspec_kw={"hspace": 0.12})
broken = [i for i in layers if (patch[:, i] == 0).all()]
boundary = (max(broken) if broken else 0) + 0.5
for a in (ax1, ax2):
    a.axvspan(-0.5, boundary, color=ORANGE, alpha=0.06, zorder=0, lw=0)

for ax, M, color, marker, ylab in (
    (ax1, probe, RED, "o", "Transfer AUROC\n(held-out families)"),
    (ax2, patch, DBLUE, "s", "P(condition fires)\nafter cue-word patch"),
):
    ax.plot(layers, M.mean(0), "-" + marker, color=color, markersize=3.5, linewidth=1.5,
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    ax.fill_between(layers, M.min(0), M.max(0), color=color, alpha=0.12, zorder=1)
    ax.axhline(0.5, color=INK, lw=0.8, linestyle=(0, (3, 2.5)), zorder=1)
    ax.set_ylabel(ylab, fontsize=9.5)
    ax.grid(axis="x", visible=False)

ax1.set_ylim(0.35, 1.06); ax1.set_yticks([0.5, 0.75, 1.0])
ax1.text(6.5, 1.01, "state readable", fontsize=8.5, color=RED, va="bottom")
ax1.text(5.5, 0.46, "chance", fontsize=8, color=MUTED, style="italic")
ax1.set_title("Where the dormant state is readable vs. where it is computed",
              fontsize=10.5, pad=10, loc="left", color=INK)
ax2.set_ylim(-0.07, 1.09); ax2.set_yticks([0, 0.5, 1.0])
ax2.set_xlabel("Layer", fontsize=9.5); ax2.set_xlim(-0.6, layers[-1] + 0.6)
ax2.set_xticks([0, 4, 8, 12, 16, 20, layers[-1]])
ax2.text(boundary - 0.5, 0.08, "computation\nsite", fontsize=8.5, color=ORANGE, ha="right", va="bottom")
ax2.text(8, 0.93, "decision committed; patch has no effect", fontsize=8.5, color=DBLUE, va="top")

fig.subplots_adjust(hspace=0.12, left=0.12, right=0.96, top=0.90, bottom=0.12)
fig.savefig(OUT / "fig2_localisation.pdf")
plt.close(fig)

p, q = probe.mean(0), patch.mean(0)
print(f"wrote figures/fig2_localisation.pdf from {len(SEEDS)} local seeds")
print(f"  probe layer 0 {p[0]:.3f} | layer 4 {p[4]:.3f} | min over 4..{layers[-1]} {p[4:].min():.3f}"
      f" (layer {4 + int(np.argmin(p[4:]))}) | layers 21-23 {[round(x, 3) for x in p[21:]]}")
print(f"  patch fully broken in all seeds at layers {broken} | layer 4 mean {q[4]:.2f}"
      f" | first no-effect layer {int(np.argmax(q == 1.0))}")
