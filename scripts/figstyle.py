"""Shared figure style: clean serif, muted earth palette, top rule, minimal spines.

Matches the visual language of recent Anthropic alignment papers: Charter serif,
light gray gridlines, only left+bottom spines, brick-red primary against a neutral
gray baseline, dotted orange reference lines with inline colored annotations.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Palette (sampled from the reference figures)
# ---------------------------------------------------------------------------
RED = "#A6392B"        # primary: the treatment / positive result
GRAY = "#9A9A9A"       # baseline / control
ORANGE = "#E07B39"     # annotations, reference lines, secondary series
YELLOW = "#DFC03C"     # tertiary series
LBLUE = "#8CBCE0"      # quaternary series
DBLUE = "#2E75A8"      # quinary series
GREEN = "#5B8C5A"      # used sparingly for "success"
INK = "#1A1A1A"        # text
SPINE = "#333333"
GRID = "#E6E6E6"
MUTED = "#6E6E6E"      # secondary text

SERIES = [RED, GRAY, ORANGE, YELLOW, LBLUE, DBLUE]


def apply_style() -> None:
    mpl.rcParams.update({
        # typography
        "font.family": "serif",
        "font.serif": ["Charter", "Bitstream Charter", "Georgia", "DejaVu Serif"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlesize": 11.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,

        # spines: left + bottom only
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.9,

        # grid
        "axes.grid": True,
        "axes.grid.axis": "both",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.axisbelow": True,

        # ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,

        # legend
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": SPINE,
        "legend.fancybox": False,
        "legend.borderpad": 0.5,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.6,

        # output
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def top_rule(fig, y: float = 0.985, x0: float = 0.02, x1: float = 0.98,
             lw: float = 1.1) -> None:
    """The thin horizontal rule above the plot area, as in the reference figures."""
    fig.add_artist(Line2D([x0, x1], [y, y], color=INK, linewidth=lw,
                          transform=fig.transFigure, clip_on=False))


def legend_box(ax, **kw):
    """Legend styled as a boxed key inside the axes."""
    defaults = dict(frameon=True, framealpha=1.0, edgecolor=SPINE,
                    fancybox=False, borderpad=0.55, labelspacing=0.45)
    defaults.update(kw)
    leg = ax.legend(**defaults)
    leg.get_frame().set_linewidth(0.8)
    return leg


def swatch_legend(fig, ax, entries, x=0.68, y_top=0.90, dy=0.115,
                  sw=0.028, sh=0.045, fontsize=9.5, title=None,
                  title_fontsize=10.5):
    """Right-hand key: colour square + wrapped description, as in the reference
    bar-chart figure. `entries` is a list of (color, text)."""
    if title:
        fig.text(x, y_top + dy * 0.72, title, fontsize=title_fontsize,
                 va="bottom", ha="left", color=INK)
    for i, (color, text) in enumerate(entries):
        yy = y_top - i * dy
        fig.patches.append(mpl.patches.Rectangle(
            (x, yy - sh * 0.5), sw, sh, transform=fig.transFigure,
            facecolor=color, edgecolor="none", clip_on=False, zorder=5))
        fig.text(x + sw + 0.014, yy, text, fontsize=fontsize, va="center",
                 ha="left", color=INK, linespacing=1.35)


def annotate(ax, text, xy, color=ORANGE, fontsize=10, ha="center", va="bottom",
             style="normal", weight="normal"):
    ax.annotate(text, xy=xy, color=color, fontsize=fontsize, ha=ha, va=va,
                style=style, weight=weight, annotation_clip=False)


def vref(ax, x, color=ORANGE, lw=1.9, dashes=(2.2, 2.0), zorder=2):
    """Dotted vertical reference line in the reference figures' style."""
    ax.axvline(x, color=color, linewidth=lw, linestyle=(0, dashes), zorder=zorder)


def href(ax, y, color=INK, lw=1.2, dashes=(3.0, 2.5), zorder=2):
    ax.axhline(y, color=color, linewidth=lw, linestyle=(0, dashes), zorder=zorder)


def tidy(ax, ylabel=None, xlabel=None, ylim=None, xlim=None):
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylim:
        ax.set_ylim(*ylim)
    if xlim:
        ax.set_xlim(*xlim)
    return ax
