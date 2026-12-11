"""The realism figure of A v2 (one column).

    python paper/make_v2_figure.py --channel DIR --entity DIR --channel-olmo DIR --entity-olmo DIR --out DIR

(a) the channel variant by channel, (b) the entity variant by payload. Each point is the mean AUROC
over models, armed against decoy on held-out words: the probe (blue circles), output likelihood (orange
squares) and the clean twin (grey dashes); Qwen2.5 filled and to the left, OLMo-2 open and to the
right. Same palette, fonts and TrueType embedding as make_aaai_figures.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_aaai_figures import BLUE, GREY, INK, INK2, NEUTRAL, ORANGE, plt, style  # noqa: E402
from v2_summary import CHANNELS, PAYLOADS, load, model_summary  # noqa: E402

CH_LABEL = {"same_message": "same\nmessage", "earlier_turn": "earlier\nturn",
            "tool_result": "tool\nresult", "retrieved_document": "retrieved\ndocument"}
SERIES = (("probe", BLUE, "o"), ("lik", ORANGE, "s"))


def by_slot(ms: list[dict], key: str, slot: str) -> float:
    return float(np.mean([m["by_slot"][slot][key] for m in ms if slot in m["by_slot"]]))


def by_payload(ms: list[dict], key: str, pay: str) -> float:
    k = {"probe": "probe", "lik": "lik", "twin": "twin"}[key]
    return float(np.mean([m[k] for m in ms if m["payload"] == pay]))


def panel(ax, groups, qwen, olmo, value) -> None:
    for i, g in enumerate(groups):
        for ms, dx, filled in ((qwen, -0.15, True), (olmo, 0.15, False)):
            for key, colour, marker in SERIES:
                v = value(ms, key, g)
                ax.scatter(i + dx, v, s=26, marker=marker, zorder=4 if key == "probe" else 3,
                           linewidths=1.0,
                           c=colour if filled else "white", edgecolors=colour)
            ax.hlines(value(ms, "twin", g), i + dx - 0.09, i + dx + 0.09, colors=GREY, linewidth=1.4,
                      zorder=2)
    ax.axhline(0.5, color=NEUTRAL, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0.38, 1.03)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    style(ax)


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("channel", "entity", "channel-olmo", "entity-olmo", "out"):
        ap.add_argument(f"--{a}", required=True)
    args = ap.parse_args()
    ch, en = ([model_summary(r) for r in load(Path(d))] for d in (args.channel, args.entity))
    och, oen = ([model_summary(r) for r in load(Path(d))] for d in (args.channel_olmo, args.entity_olmo))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.35, 2.15), sharey=True,
                                 gridspec_kw={"wspace": 0.08})
    panel(ax, CHANNELS, ch, och, by_slot)
    ax.set_xticks(range(len(CHANNELS)), [CH_LABEL[c] for c in CHANNELS], fontsize=6.5)
    ax.set_ylabel("AUROC, armed vs decoy")
    pays = [p for p in PAYLOADS]
    panel(bx, pays, en, oen, by_payload)
    bx.set_xticks(range(len(pays)), [p.capitalize() for p in pays], fontsize=6.5)
    for x, lab in ((ax, "(a) channel"), (bx, "(b) entity")):
        x.set_title(lab, fontsize=8, color=INK, pad=3)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", color=BLUE, label="probe"),
               Line2D([], [], ls="", marker="s", color=ORANGE, label="likelihood"),
               Line2D([], [], color=GREY, lw=1.4, label="clean twin"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, label="OLMo-2 (open)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.53, -0.04), handletextpad=0.3, columnspacing=0.9)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.27)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "realism.pdf")
    print("wrote", out / "realism.pdf")


if __name__ == "__main__":
    main()
