"""Charts for the notebooks, in one house style.

One highlight colour (HIGHLIGHT) for the bar or segment the chart is about, grey for the
rest, a title that states the takeaway, direct labels instead of gridlines, white
background (so charts read on GitHub in light and dark mode).
"""

import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

HIGHLIGHT = "#E50914"
GREY = "#BDBDBD"
INK = "#222222"      # titles and labels
MUTED = "#6B6B6B"    # subtitles, axis text
SURFACE = "#FFFFFF"


def _frame(height: float, title: str, subtitle: str = "") -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(9, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
    ax.xaxis.set_major_locator(NullLocator())   # values are labelled on the bars instead
    ax.xaxis.set_minor_locator(NullLocator())
    return fig, ax


def funnel_chart(funnel: pd.DataFrame, title: str) -> Figure:
    """Horizontal bars of films left after each step (log scale), top to bottom.

    Where `matched` is known, the red part of a bar is the share of its films matched to
    The Numbers, and the grey part the share that is not.
    """
    subtitle = ("Bar length: films left (log scale).  Red share: films matched to "
                "The Numbers; grey share: the rest.")
    fig, ax = _frame(0.6 * len(funnel) + 1.4, title, subtitle)
    rows = funnel.iloc[::-1].reset_index(drop=True)          # first step on top
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(NullLocator())   # the log scale brings its own ticks back
    ax.xaxis.set_minor_locator(NullLocator())
    left = 1
    for y, r in rows.iterrows():
        if pd.isna(r["matched"]):
            ax.barh(y, r["films"] - left, left=left, height=0.6, color=GREY)
            label = f"{r['films']:,}"
        else:
            # Split the bar's drawn (log) length in proportion to the matched share.
            share = r["matched"] / r["films"] if r["films"] else 0
            split = left * (r["films"] / left) ** share
            ax.barh(y, split - left, left=left, height=0.6, color=HIGHLIGHT,
                    edgecolor=SURFACE, linewidth=2)
            ax.barh(y, r["films"] - split, left=split, height=0.6, color=GREY,
                    edgecolor=SURFACE, linewidth=2)
            label = f"{r['films']:,}  ({r['matched']:,} matched, {share:.0%})"
        ax.text(r["films"] * 1.15, y, label, va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), rows["step"])
    ax.set_xlim(left, funnel["films"].max() * 60)            # room for the labels
    ax.legend(handles=[Patch(color=HIGHLIGHT, label="Matched to The Numbers"),
                       Patch(color=GREY, label="Not matched")],
              loc="upper left", bbox_to_anchor=(0, 0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def ranked_bars(values: pd.Series, title: str, subtitle: str = "", highlight: int = 0,
                fmt: str = "{:,.0f}") -> Figure:
    """Horizontal bars, largest on top; the bar at position `highlight` is in HIGHLIGHT."""
    values = values.sort_values(ascending=False)
    fig, ax = _frame(0.45 * len(values) + 1.3, title, subtitle)
    rows = values.iloc[::-1]
    colours = [HIGHLIGHT if i == len(values) - 1 - highlight else GREY for i in range(len(values))]
    ax.barh(range(len(rows)), rows.to_numpy(), height=0.6, color=colours)
    for y, v in enumerate(rows.to_numpy()):
        ax.text(v + values.max() * 0.01, y, fmt.format(v), va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), rows.index)
    ax.set_xlim(0, values.max() * 1.12)
    fig.tight_layout()
    return fig
