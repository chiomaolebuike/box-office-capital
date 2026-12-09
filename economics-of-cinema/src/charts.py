"""Charts for the notebooks, in one house style.

One highlight colour (HIGHLIGHT) for the bar or segment the chart is about, grey for the
rest, a title that states the takeaway, direct labels instead of gridlines, white
background (so charts read on GitHub in light and dark mode).
"""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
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


# ---------- Act II: where the money is earned (shares, linear 0-100%) ----------

def _percent(x: float, _pos=None) -> str:
    return f"{x:.0%}"


def _year_frame(title: str, subtitle: str = "") -> tuple[Figure, plt.Axes]:
    """A wide chart with release years along the bottom: left and bottom axes only."""
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10, parse_math=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(length=0, labelsize=9, labelcolor=MUTED)
    return fig, ax


def _yearly_line(ax: plt.Axes, values: pd.Series, excluded_years: list[int], label: str) -> None:
    """The yearly value as a red line, excluded years as hollow points, a dashed straight-line
    trend fitted without them, the excluded years shaded and labelled, and the first and last
    kept values written on the line."""
    years = values.index.to_numpy()
    kept = ~values.index.isin(excluded_years)
    ax.plot(years, values, color=HIGHLIGHT, linewidth=2, label=label)
    ax.plot(years[~kept], values[~kept], "o", markersize=8, color=SURFACE,
            markeredgecolor=HIGHLIGHT, markeredgewidth=2, zorder=3)
    if kept.sum() >= 2:
        slope, intercept = np.polyfit(years[kept], values[kept], 1)
        ax.plot(years, intercept + slope * years, color=INK, linewidth=1, linestyle=(0, (4, 3)),
                label="straight-line trend, COVID years left out")
    for year in excluded_years:
        if year in values.index:
            ax.axvspan(year - 0.5, year + 0.5, color=EMPTY, zorder=0)
    if any(y in values.index for y in excluded_years):
        ax.text(np.mean(excluded_years), 0.98, "COVID\nyears", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=MUTED)
    for year in (years[0], years[kept][-1]):
        ax.annotate(_percent(values[year]), (year, values[year]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=9, color=INK, fontweight="bold")


def share_trend_chart(by_year: pd.DataFrame, title: str, subtitle: str = "",
                      excluded_years: list[int] | None = None) -> Figure:
    """Median domestic share per release year (red line) inside its 25th-75th percentile band (grey).

    `by_year` is share_summary(..., "release_year"). Years in `excluded_years` (the COVID
    years) are drawn as hollow points and left out of the dashed straight-line trend.
    """
    excluded_years = excluded_years or []
    fig, ax = _year_frame(title, subtitle)
    ax.fill_between(by_year.index.to_numpy(), by_year["p25"], by_year["p75"], color=GREY, alpha=0.35,
                    linewidth=0, label="middle half of films (25th-75th percentile)")
    _yearly_line(ax, by_year["median"], excluded_years, "median film")
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
    ax.text(1.0, 0.5, " half at home", transform=ax.get_yaxis_transform(), va="center",
            fontsize=8, color=MUTED)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    ax.set_ylabel("Domestic share of worldwide gross", fontsize=9, color=MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def franchise_share_chart(by_year: pd.DataFrame, title: str, subtitle: str = "",
                          excluded_years: list[int] | None = None,
                          partial_years: list[int] | None = None) -> Figure:
    """Share of each year's films that are franchise films (red line), with the films per year as grey bars.

    `by_year` is franchise_share(): films, franchise_films, share. Years in
    `excluded_years` (COVID) are hollow points, left out of the dashed straight-line trend.
    Years in `partial_years` (too few films so far) are pale hollow points off the line,
    labelled with their film count, and also left out of the trend.
    """
    excluded_years, partial_years = excluded_years or [], partial_years or []
    fig, ax = _year_frame(title, subtitle)
    full = by_year[~by_year.index.isin(partial_years)]
    _yearly_line(ax, full["share"], excluded_years, "franchise films, share of the year's films")
    for year in partial_years:
        if year in by_year.index:
            share = by_year.loc[year, "share"]
            ax.plot(year, share, "o", markersize=8, color=SURFACE, markeredgecolor=GREY,
                    markeredgewidth=2, zorder=3)
            ax.annotate(f"{year}: only {int(by_year.loc[year, 'films'])} films", (year, share),
                        xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    top = max(0.3, by_year["share"].max() * 1.25)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    ax.set_ylabel("Franchise films, share of all films", fontsize=9, color=MUTED)
    films = ax.twinx()
    films.bar(by_year.index, by_year["films"], width=0.7, color=GREY, alpha=0.35, zorder=0,
              label="films that year (right axis)")
    films.set_ylim(0, by_year["films"].max() * 3)     # keep the bars in the bottom third
    films.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)
    for side in ("top", "left", "bottom"):
        films.spines[side].set_visible(False)
    films.spines["right"].set_color(GREY)
    films.tick_params(length=0, labelsize=8, labelcolor=MUTED)
    films.set_ylabel("Films", fontsize=9, color=MUTED)
    handles = ax.get_legend_handles_labels()[0] + films.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def share_range_chart(summary: pd.DataFrame, title: str, subtitle: str = "",
                      highlight: str | None = None) -> Figure:
    """One row per group: a bar from the 25th to the 75th percentile of domestic share, a dot at the median.

    `summary` is share_summary() output; rows run top to bottom in the order given, each
    labelled with its median and n. Linear 0-100% scale, with a reference line at 50%.
    """
    fig, ax = _frame(0.5 * len(summary) + 1.6, title, subtitle)
    rows = summary.iloc[::-1]
    for y, (name, r) in enumerate(rows.iterrows()):
        colour = HIGHLIGHT if name == highlight else GREY
        ax.plot([r["p25"], r["p75"]], [y, y], color=colour, linewidth=9, solid_capstyle="butt")
        ax.plot(r["median"], y, "o", markersize=9, color=SURFACE, markeredgecolor=INK, markeredgewidth=2)
        ax.text(1.02, y, f"median {_percent(r['median'])}   n = {int(r['films']):,}", va="center",
                fontsize=9, color=INK if name == highlight else MUTED,
                fontweight="bold" if name == highlight else "normal")
    ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
    ax.text(0.5, 1.0, "half at home", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), rows.index)
    ax.set_xlim(0, 1.32)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.tick_params(axis="x", length=0, labelsize=9, labelcolor=MUTED)
    ax.spines["bottom"].set_visible(False)
    ax.legend(handles=[Patch(color=GREY, label="middle half of films (25th-75th percentile)")],
              loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def split_bars(table: pd.DataFrame, title: str, subtitle: str = "", fmt=_percent,
               highlight: str | None = None) -> Figure:
    """Paired horizontal bars: one row per group (top to bottom in the order given), one bar per column.

    `table` has groups as rows (e.g. budget tiers) and two columns (e.g. "More domestic",
    "More international"). The column named `highlight` is red, the other grey; every bar
    carries its value, and the legend names both.
    """
    rows = table.iloc[::-1]
    columns = list(table.columns)
    highlight = highlight or columns[-1]
    fig, ax = _frame(0.7 * len(table) + 1.6, title, subtitle)
    height = 0.36
    for k, column in enumerate(columns):
        colour = HIGHLIGHT if column == highlight else GREY
        offset = (k - (len(columns) - 1) / 2) * height
        ys = [y - offset for y in range(len(rows))]
        ax.barh(ys, rows[column].to_numpy(), height=height - 0.04, color=colour, label=column)
        for y, v in zip(ys, rows[column].to_numpy()):
            ax.text(v + table.to_numpy().max() * 0.01, y, fmt(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), rows.index)
    ax.set_xlim(0, table.to_numpy().max() * 1.15)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0), ncol=len(columns), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def slate_chart(summary: pd.DataFrame, title: str, subtitle: str = "", highlight: str | None = None) -> Figure:
    """Two panels of columns by slate band: the median film's real gross (left) and multiple (right).

    `summary` is slate_summary(). The band named `highlight` is red, the others grey; a band
    without enough studio-years is drawn pale with "too few" under it. Each column carries
    its value, each band its studio-years.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        fig.text(0.02, 0.9, subtitle, ha="left", va="top", fontsize=10, color=MUTED, parse_math=False)
    labels = [f"{band}\n{int(n):,} studio-yrs" + ("" if ok else "\ntoo few")
              for band, n, ok in zip(summary.index, summary["studio_years"], summary["enough"])]
    colours = [HIGHLIGHT if band == highlight else (GREY if ok else EMPTY)
               for band, ok in zip(summary.index, summary["enough"])]
    panels = [("median_real_gross", "Median film's worldwide gross\n(2024 dollars)", _money),
              ("median_multiple", "Median film's gross multiple", lambda x, _p=None: _multiple(x))]
    for ax, (column, name, fmt) in zip(axes, panels):
        values = summary[column].to_numpy()
        ax.bar(range(len(values)), values, width=0.65, color=colours)
        for x, v in enumerate(values):
            ax.text(x, v, fmt(v), ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
        ax.set_xticks(range(len(values)), labels, fontsize=8, color=INK)
        ax.set_title(name, loc="left", fontsize=10, color=INK, parse_math=False)
        ax.set_ylim(0, values.max() * 1.18)
        ax.yaxis.set_major_locator(NullLocator())
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.tick_params(length=0)
    axes[0].set_xlabel("Films the studio released that year", fontsize=9, color=MUTED)
    axes[1].set_xlabel("Films the studio released that year", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return fig


# ---------- Epilogue: the top five as pitches ----------

def pitch_scorecard_chart(card: pd.DataFrame, threshold: float, title: str, subtitle: str = "",
                          highlight: str | None = None,
                          label_side: dict[str, str] | None = None) -> Figure:
    """Each film's predicted chance of a hit (x) against the multiple it earned (y, log).

    `card` has `title`, `chance_logistic` and `actual_multiple`. A dashed vertical line marks
    `threshold` (called a hit to its right), a dashed horizontal line the 2.5x hit line; a film
    in the top right was called a hit and was one. The `highlight` film is red, the rest grey;
    every film is labelled, to the right unless `label_side` says "left" for it.
    """
    label_side = label_side or {}
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=SURFACE)
    fig.suptitle(textwrap.fill(title, 80), x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK,
                 parse_math=False)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10, parse_math=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)

    for _, r in card.iterrows():
        on = r["title"] == highlight
        ax.scatter(r["chance_logistic"], r["actual_multiple"], s=90 if on else 60,
                   color=HIGHLIGHT if on else GREY, edgecolors=SURFACE, linewidths=2, zorder=3)
        left = label_side.get(r["title"]) == "left"
        ax.annotate(f"{r['title']}\n{r['chance_logistic']:.0%} chance, earned {_multiple(r['actual_multiple'])}",
                    (r["chance_logistic"], r["actual_multiple"]), xytext=(-9 if left else 9, 0),
                    textcoords="offset points", ha="right" if left else "left", va="center",
                    fontsize=9, color=INK, zorder=4, parse_math=False,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1, "alpha": 0.9})

    ax.axvline(threshold, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
    ax.text(threshold, 1.0, f" called a hit above {threshold:.0%}", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8, color=MUTED)
    ax.axhline(BREAKEVEN_LINE, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
    ax.text(1.0, BREAKEVEN_LINE, " 2.5x: hit", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8, color=MUTED)

    ax.set_yscale("log")
    _log_axis(ax, "y", _tick)
    ax.yaxis.set_major_locator(FixedLocator([1, 2.5, 10, 100, 1000]))
    ax.set_ylim(1, 2000)
    ax.set_xlim(0.1, 0.9)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.tick_params(axis="x", length=0, labelsize=9, labelcolor=MUTED)
    ax.set_xlabel("Predicted chance of a hit, before release (logistic regression)", fontsize=9, color=MUTED)
    ax.set_ylabel("Worldwide gross / budget (log)", fontsize=9, color=MUTED)
    fig.tight_layout()
    return fig

