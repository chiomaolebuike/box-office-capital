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
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator

HIGHLIGHT = "#E50914"
GREY = "#BDBDBD"
INK = "#222222"      # titles and labels
MUTED = "#6B6B6B"    # subtitles, axis text
SURFACE = "#FFFFFF"


def _frame(height: float, title: str, subtitle: str = "") -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(9, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10,
                     parse_math=False)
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


# ---------- Acts I and II: money and multiples on log scales ----------
#
# Multiples and money run over five orders of magnitude, so these charts use log scales.
# A multiple of 0 (a gross of a few dollars) cannot sit on a log scale; it is drawn at
# MULTIPLE_FLOOR and the subtitle says so where it matters.

MULTIPLE_FLOOR = 0.001
BREAKEVEN_LINE = 2.5
REFERENCE_LINES = {1.0: "1x: gross = budget", BREAKEVEN_LINE: "2.5x: hit"}
EMPTY = "#F2F2F2"    # grid cells with too few films to read


def _multiple(x: float) -> str:
    """0.0391 -> '0.04x', 1.2551 -> '1.3x', 13.7 -> '14x'."""
    if x < 0.1:
        return f"{x:.2f}x"
    return f"{x:.1f}x" if x < 10 else f"{x:.0f}x"


def _tick(x: float, _pos=None) -> str:
    """Log-axis label for a multiple: 0.001 -> '0.001x', 2.0 -> '2x', 10000 -> '10,000x'."""
    return f"{x:,g}x"


def _money(x: float, _pos=None) -> str:
    """2_300_000 -> '$2.3M', 1_100_000_000 -> '$1.1B'."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= size:
            return f"${x / size:.3g}{unit}"
    return f"${x:.0f}"


def _reference_lines(ax: plt.Axes, axis: str = "x", label: bool = True) -> None:
    """Dashed lines at 1x and 2.5x, labelled once (instead of gridlines)."""
    for value, text in REFERENCE_LINES.items():
        line = ax.axvline if axis == "x" else ax.axhline
        line(value, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
        if label and axis == "x":
            # 1x labelled to the left of its line and 2.5x to the right, so they never collide
            left = value < BREAKEVEN_LINE
            ax.text(value, 1.0, f"{text} " if left else f" {text}", transform=ax.get_xaxis_transform(),
                    ha="right" if left else "left", va="bottom", fontsize=8, color=MUTED)
        elif label:
            ax.text(1.0, value, f" {text}", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=8, color=MUTED)


def _log_axis(ax: plt.Axes, axis: str, formatter) -> None:
    """A few muted labels on a log axis, no gridlines."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(LogLocator(base=10))
    target.set_minor_locator(NullLocator())
    target.set_major_formatter(FuncFormatter(formatter))
    ax.tick_params(axis=axis, length=0, labelsize=9, labelcolor=MUTED)


def spread_chart(spread: pd.DataFrame, title: str, subtitle: str = "",
                 highlight: str | None = None) -> Figure:
    """One row per group: a thin line from p10 to p90, a thick bar from p25 to p75, a dot at the median.

    `spread` is outcome_spread() output (columns p10, p25, median, p75, p90), optionally with
    `films`. Groups run top to bottom in the order given. Log scale; reference lines at 1x and 2.5x.
    The row named `highlight` is in HIGHLIGHT, the rest grey.
    """
    fig, ax = _frame(0.55 * len(spread) + 1.8, title, subtitle)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    rows = spread.iloc[::-1]
    clip = rows[["p10", "p25", "median", "p75", "p90"]].clip(lower=MULTIPLE_FLOOR)
    for y, (name, r) in enumerate(clip.iterrows()):
        colour = HIGHLIGHT if name == highlight else GREY
        ink = INK if name == highlight else MUTED
        ax.plot([r["p10"], r["p90"]], [y, y], color=colour, linewidth=1.5, solid_capstyle="round")
        ax.plot([r["p25"], r["p75"]], [y, y], color=colour, linewidth=9, solid_capstyle="butt")
        ax.plot(r["median"], y, "o", markersize=9, color=SURFACE, markeredgecolor=INK, markeredgewidth=2)
        ax.text(r["p10"] / 1.12, y, _multiple(rows.loc[name, "p10"]), ha="right", va="center",
                fontsize=8, color=MUTED)
        n = f"   n = {rows.loc[name, 'films']:,}" if "films" in rows else ""
        ax.text(r["p90"] * 1.12, y, f"{_multiple(rows.loc[name, 'p90'])}{n}", ha="left", va="center",
                fontsize=8, color=MUTED)
        ax.text(r["median"], y + 0.32, f"median {_multiple(rows.loc[name, 'median'])}", ha="center",
                va="bottom", fontsize=9, color=ink, fontweight="bold" if name == highlight else "normal")
    _reference_lines(ax)
    ax.set_yticks(range(len(rows)), rows.index)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlim(clip["p10"].min() / 4, clip["p90"].max() * 8)
    ax.legend(handles=[Patch(color=GREY, label="middle half of films (25th-75th percentile)"),
                       plt.Line2D([], [], color=GREY, linewidth=1.5, label="80% of films (10th-90th)")],
              loc="upper left", bbox_to_anchor=(0, 0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def budget_scatter_pair(films: pd.DataFrame, title: str, correlation: pd.Series | None = None) -> Figure:
    """Two panels, real budget on both x axes (log): real gross (left) and gross multiple (right).

    Each film is a grey dot; the red line joins the median of each budget tier, so the
    absolute view and the efficiency view sit side by side. `correlation` (rank_correlation()
    output) is printed in each panel's title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 95), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    tiers = films.groupby("budget_tier", observed=True)
    panels = [("real_gross", "Worldwide gross, 2024 dollars", _money),
              ("gross_multiple", "Gross multiple (gross / budget)", _tick)]
    for ax, (column, label, fmt) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GREY)
        y = films[column].clip(lower=MULTIPLE_FLOOR) if column == "gross_multiple" else films[column]
        ax.scatter(films["real_budget"], y, s=4, color=GREY, alpha=0.35, linewidths=0, rasterized=True)
        med = tiers[["real_budget", column]].median()
        ax.plot(med["real_budget"], med[column], "-o", color=HIGHLIGHT, linewidth=2, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        top = med[column].iloc[-1]
        ax.text(med["real_budget"].iloc[-1], top * 4,
                f"tier medians\n$200M+: {_money(top) if column == 'real_gross' else _multiple(top)}",
                fontsize=8, color=INK, va="bottom", ha="center", parse_math=False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _log_axis(ax, "x", _money)
        _log_axis(ax, "y", fmt)
        ax.set_xlabel("Production budget, 2024 dollars (log)", fontsize=9, color=MUTED)
        rho = f": Spearman {correlation[column]:.2f}" if correlation is not None else ""
        ax.set_title(f"{label} (log){rho}", loc="left", fontsize=10, color=MUTED, pad=8)
        if column == "gross_multiple":
            _reference_lines(ax, axis="y")
            ax.set_ylim(MULTIPLE_FLOOR / 2, films[column].max() * 2)
    fig.tight_layout()
    return fig


def grid_heatmap(grid: pd.DataFrame, title: str, subtitle: str = "", value: str = "median",
                 fmt=_multiple, log: bool = True) -> Figure:
    """Genre rows x budget-tier columns, one hue from light to HIGHLIGHT for `value`.

    `grid` is genre_tier_grid() output. Every cell shows its n; cells where `enough` is
    False are light grey with only n shown, so a thin cell never reads as a result.
    """
    genres = list(grid.index.get_level_values("genre").unique())       # keep the grid's order
    tiers = list(grid.index.get_level_values("budget_tier").unique())
    table = grid[value].where(grid["enough"]).unstack("budget_tier").reindex(index=genres, columns=tiers)
    films = grid["films"].unstack("budget_tier").reindex(index=genres, columns=tiers)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(genres) + 1.8), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10,
                     parse_math=False)
    cmap = LinearSegmentedColormap.from_list("house", ["#FCE8E9", HIGHLIGHT])
    known = table.stack()
    norm = (LogNorm if log else Normalize)(vmin=known.min(), vmax=known.max())
    for i, genre in enumerate(genres):
        for j, tier in enumerate(tiers):
            v, n = table.loc[genre, tier], films.loc[genre, tier]
            readable = pd.notna(v)
            colour = cmap(norm(v)) if readable else EMPTY
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=colour, edgecolor=SURFACE, linewidth=2))
            dark = readable and norm(v) > 0.6
            ink = SURFACE if dark else (INK if readable else MUTED)
            if readable:
                ax.text(j + 0.5, i + 0.42, fmt(v), ha="center", va="center", fontsize=10,
                        fontweight="bold", color=ink)
            ax.text(j + 0.5, i + (0.78 if readable else 0.5), f"n={n:,}", ha="center", va="center",
                    fontsize=7, color=ink)
    ax.set_xlim(0, len(tiers))
    ax.set_ylim(len(genres), 0)
    ax.set_xticks([j + 0.5 for j in range(len(tiers))], tiers)
    ax.set_yticks([i + 0.5 for i in range(len(genres))], genres)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=9, labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(handles=[Patch(facecolor=EMPTY, edgecolor=GREY, label="fewer than 30 films: not read")],
              loc="upper left", bbox_to_anchor=(0, 0), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def rank_slope(popularity: pd.DataFrame, title: str, subtitle: str = "",
               highlight: list[str] | None = None) -> Figure:
    """Each genre's rank by films made (left) joined to its rank by median multiple (right).

    `popularity` is genre_popularity() output. Genres in `highlight` are red; a flat line
    means popularity and returns agree, a steep one that they disagree.
    """
    highlight = highlight or []
    n = len(popularity)
    fig, ax = plt.subplots(figsize=(9, 0.42 * n + 1.8), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10,
                     parse_math=False)
    order = sorted(popularity.index, key=lambda g: g in highlight)   # highlighted drawn last, on top
    for genre in order:
        r = popularity.loc[genre]
        on = genre in highlight
        colour, ink = (HIGHLIGHT, INK) if on else (GREY, MUTED)
        ax.plot([0, 1], [r["popularity_rank"], r["returns_rank"]], "-o", color=colour,
                linewidth=2.5 if on else 1.2, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
        weight = "bold" if on else "normal"
        ax.text(-0.04, r["popularity_rank"], f"{genre}  {int(r['films']):,} films", ha="right", va="center",
                fontsize=9, color=ink, fontweight=weight)
        ax.text(1.04, r["returns_rank"], f"{_multiple(r['median_multiple'])}  {genre}", ha="left",
                va="center", fontsize=9, color=ink, fontweight=weight)
    for x, label in ((0, "Rank by films made"), (1, "Rank by median multiple")):
        ax.text(x, 0.1, label, ha="center", va="bottom", fontsize=9, color=MUTED, fontweight="bold")
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(n + 0.6, -0.4)
    ax.axis("off")
    fig.tight_layout()
    return fig


def risk_scatter(grid: pd.DataFrame, title: str, subtitle: str = "",
                 highlight: list[tuple[str, str]] | None = None,
                 label_side: dict[tuple[str, str], str] | None = None) -> Figure:
    """Readable genre x tier cells: spread (x, log) against median multiple (y, log).

    Top left is the best bet (high median, narrow spread); bottom right the worst gamble.
    Cells in `highlight` are red and labelled, to the right of the dot unless `label_side`
    names another side ("left" or "below") for that cell; the rest are grey dots.
    """
    highlight = highlight or []
    label_side = label_side or {}
    placement = {"right": ((8, 0), "left", "center"), "left": ((-8, 0), "right", "center"),
                 "below": ((-4, -8), "left", "top")}
    cells = grid[grid["enough"]]
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10,
                     parse_math=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    on = cells.index.isin(highlight)
    ax.scatter(cells.loc[~on, "spread"], cells.loc[~on, "median"], s=40, color=GREY,
               edgecolors=SURFACE, linewidths=1.5, zorder=2)
    ax.scatter(cells.loc[on, "spread"], cells.loc[on, "median"], s=70, color=HIGHLIGHT,
               edgecolors=SURFACE, linewidths=2, zorder=3)
    for (genre, tier), r in cells[on].iterrows():
        offset, ha, va = placement[label_side.get((genre, tier), "right")]
        ax.annotate(f"{genre}, {tier}\nmedian {_multiple(r['median'])}, flops {r['flop_rate']:.0%}",
                    (r["spread"], r["median"]), xytext=offset, textcoords="offset points",
                    fontsize=8, color=INK, ha=ha, va=va, zorder=4,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1, "alpha": 0.9})
    ax.set_xscale("log")
    ax.set_yscale("log")
    _log_axis(ax, "x", _tick)
    _log_axis(ax, "y", _tick)
    ax.yaxis.set_major_locator(FixedLocator([0.6, 1, 1.5, 2, 3]))
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30]))
    ax.set_xlabel("Spread: 75th percentile multiple / 25th percentile (log). Wider = bigger gamble",
                  fontsize=9, color=MUTED)
    ax.set_ylabel("Median gross multiple (log)", fontsize=9, color=MUTED)
    _reference_lines(ax, axis="y")
    fig.tight_layout()
    return fig
