"""Tests for src/charts.py: the right bars, in the right colours, in the right order."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.analysis import genre_popularity, genre_tier_grid, outcome_spread
from src.charts import (
    EMPTY,
    GREY,
    HIGHLIGHT,
    MULTIPLE_FLOOR,
    budget_scatter_pair,
    franchise_share_chart,
    funnel_chart,
    grid_heatmap,
    pitch_scorecard_chart,
    rank_slope,
    ranked_bars,
    risk_scatter,
    share_range_chart,
    share_trend_chart,
    slate_chart,
    split_bars,
    spread_chart,
)


def colours(ax):
    return [mcolors.to_hex(p.get_facecolor()).lower() for p in ax.patches]


def test_funnel_splits_bars_where_matching_is_known():
    f = pd.DataFrame({"step": ["All", "Released", "Final"], "films": [1_000_000, 50_000, 5_000],
                      "matched": pd.array([pd.NA, 2_000, 3_000], dtype="Int64")})
    fig = funnel_chart(f, "title")
    ax = fig.axes[0]
    # 1 bar for "All", 2 segments each for the other two
    assert len(ax.patches) == 5
    assert colours(ax).count(HIGHLIGHT.lower()) == 2
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Final", "Released", "All"]
    assert any("3,000 matched, 60%" in t.get_text() for t in ax.texts)
    plt.close(fig)


def test_ranked_bars_highlights_one_bar_largest_on_top():
    s = pd.Series({"small": 5, "big": 50, "middle": 20})
    fig = ranked_bars(s, "title")
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["small", "middle", "big"]
    assert colours(ax) == [GREY.lower(), GREY.lower(), HIGHLIGHT.lower()]   # "big" is on top
    plt.close(fig)


# ---------- Acts I and II ----------

def films(multiples: dict[tuple[str, str], list[float]]) -> pd.DataFrame:
    """Hand-made films: {(genre, tier): [multiples]}, budget rising with the tier."""
    budgets = {"Under $10M": 5e6, "$10-50M": 20e6, "$50-100M": 70e6, "$100-200M": 150e6, "$200M+": 250e6}
    rows = [{"primary_genre": g, "budget_tier": t, "gross_multiple": m, "breakeven_flag": m >= 2.5,
             "real_budget": budgets[t], "real_gross": budgets[t] * m}
            for (g, t), ms in multiples.items() for m in ms]
    return pd.DataFrame(rows)


def line_colours(ax):
    return [mcolors.to_hex(line.get_color()).lower() for line in ax.lines]


def test_spread_chart_one_row_per_group_in_order_with_n():
    spread = outcome_spread(films({("Drama", "Under $10M"): [0.1, 1, 10],
                                   ("Drama", "$200M+"): [2, 3, 4]}), "budget_tier")
    spread["films"] = [3, 3]
    fig = spread_chart(spread, "title", highlight="Under $10M")
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["$200M+", "Under $10M"]  # first group on top
    assert ax.get_xscale() == "log"
    assert HIGHLIGHT.lower() in line_colours(ax)
    assert any("n = 3" in t.get_text() for t in ax.texts)
    assert any(t.get_text() == "median 3.0x" for t in ax.texts)
    plt.close(fig)


def test_spread_chart_draws_a_zero_multiple_at_the_floor():
    spread = pd.DataFrame({"p10": [0.0], "p25": [0.5], "median": [1.0], "p75": [2.0], "p90": [4.0]},
                          index=["Under $10M"])
    fig = spread_chart(spread, "title")
    assert min(min(line.get_xdata()) for line in fig.axes[0].lines) == MULTIPLE_FLOOR
    plt.close(fig)


def test_budget_scatter_pair_shows_gross_and_multiple_with_correlations():
    df = films({("Drama", "Under $10M"): [0.5, 2.0], ("Drama", "$200M+"): [2.0, 4.0]})
    df["budget_tier"] = pd.Categorical(df["budget_tier"], ["Under $10M", "$200M+"], ordered=True)
    fig = budget_scatter_pair(df, "title", pd.Series({"real_gross": 0.78, "gross_multiple": 0.06}))
    left, right = fig.axes
    assert "Spearman 0.78" in left.get_title(loc="left") and "Spearman 0.06" in right.get_title(loc="left")
    assert left.get_yscale() == right.get_yscale() == "log"
    medians = [line for line in right.lines if mcolors.to_hex(line.get_color()).lower() == HIGHLIGHT.lower()]
    assert list(medians[0].get_ydata()) == [1.25, 3.0]       # tier medians of the multiple
    plt.close(fig)


def test_grid_heatmap_greys_thin_cells_and_shows_n_everywhere():
    df = films({("Drama", "Under $10M"): [1.0] * 40 + [3.0] * 20, ("Drama", "$200M+"): [3.0] * 5})
    grid = genre_tier_grid(df)
    fig = grid_heatmap(grid, "title")
    ax = fig.axes[0]
    assert len(ax.patches) == len(grid)                      # one square per cell
    fills = colours(ax)
    assert fills.count(EMPTY.lower()) == len(grid) - 1       # only one cell has 30+ films
    texts = [t.get_text() for t in ax.texts]
    assert "n=60" in texts and "n=5" in texts and "n=0" in texts
    assert "1.0x" in texts                                   # the readable cell's median
    assert next(t.get_text() for t in ax.get_xticklabels()) == "Under $10M"   # tiers in order
    plt.close(fig)


def test_rank_slope_highlights_the_named_genres():
    df = films({("Drama", "Under $10M"): [1.0] * 150, ("Horror", "Under $10M"): [3.0] * 100})
    fig = rank_slope(genre_popularity(df), "title", highlight=["Horror"])
    ax = fig.axes[0]
    assert line_colours(ax) == [GREY.lower(), HIGHLIGHT.lower()]   # highlighted drawn last
    texts = [t.get_text() for t in ax.texts]
    assert "Drama  150 films" in texts and "3.0x  Horror" in texts
    plt.close(fig)


def test_risk_scatter_plots_only_readable_cells_and_labels_highlights():
    df = films({("Drama", "Under $10M"): [0.5, 1, 2] * 40, ("Drama", "$10-50M"): [2, 3] * 20,
                ("Drama", "$200M+"): [5.0] * 3})
    grid = genre_tier_grid(df)
    fig = risk_scatter(grid, "title", highlight=[("Drama", "$10-50M")])
    ax = fig.axes[0]
    grey, red = ax.collections
    assert len(grey.get_offsets()) == 1 and len(red.get_offsets()) == 1   # the 3-film cell is left out
    assert any(t.get_text().startswith("Drama, $10-50M") for t in ax.texts)
    plt.close(fig)


def test_risk_scatter_can_put_a_label_left_of_its_dot():
    df = films({("Drama", "$10-50M"): [2, 3] * 20, ("Drama", "Under $10M"): [0.5, 1, 2] * 40})
    fig = risk_scatter(genre_tier_grid(df), "title", highlight=[("Drama", "$10-50M"), ("Drama", "Under $10M")],
                       label_side={("Drama", "$10-50M"): "left"})
    sides = {t.get_text().split("\n")[0]: t.get_ha() for t in fig.axes[0].texts
             if t.get_text().startswith("Drama")}            # the cell labels, not the 1x/2.5x lines
    assert sides == {"Drama, $10-50M": "right", "Drama, Under $10M": "left"}   # ha=right sits to the left
    plt.close(fig)



# ---------- Act II: shares ----------

def share_table(medians: dict) -> pd.DataFrame:
    return pd.DataFrame({"films": [40] * len(medians), "p25": [m - 0.1 for m in medians.values()],
                         "median": list(medians.values()), "p75": [m + 0.1 for m in medians.values()]},
                        index=list(medians))


def test_share_trend_chart_marks_covid_years_and_leaves_them_out_of_the_trend():
    by_year = share_table({2000: 0.6, 2001: 0.5, 2002: 0.4, 2020: 0.9})
    fig = share_trend_chart(by_year, "title", excluded_years=[2020])
    ax = fig.axes[0]
    median_line, hollow, trend = ax.lines[:3]
    assert list(median_line.get_ydata()) == [0.6, 0.5, 0.4, 0.9]
    assert list(hollow.get_xdata()) == [2020]                       # the COVID year, hollow
    assert trend.get_ydata()[0] == pytest.approx(0.6)               # fitted on 2000-2002 only
    assert trend.get_ydata()[2] == pytest.approx(0.4)
    assert any("COVID" in t.get_text() for t in ax.texts)
    plt.close(fig)


def test_share_range_chart_rows_in_order_with_median_and_n():
    fig = share_range_chart(share_table({"Comedy": 0.64, "Adventure": 0.40}), "title", highlight="Comedy")
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Adventure", "Comedy"]   # first row on top
    assert any(t.get_text().startswith("median 64%") and "n = 40" in t.get_text() for t in ax.texts)
    assert HIGHLIGHT.lower() in line_colours(ax)
    plt.close(fig)


def test_split_bars_two_bars_per_group_highlighting_one_column():
    table = pd.DataFrame({"More domestic": [0.27, 0.54], "More international": [0.63, 0.49]},
                         index=["$200M+", "Under $10M"])
    fig = split_bars(table, "title")
    ax = fig.axes[0]
    assert len(ax.patches) == 4
    assert colours(ax).count(HIGHLIGHT.lower()) == 2               # the last column is red by default
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Under $10M", "$200M+"]
    assert {"63%", "27%", "54%", "49%"} <= {t.get_text() for t in ax.texts}
    plt.close(fig)


def test_franchise_share_chart_keeps_partial_years_off_the_line():
    by_year = pd.DataFrame({"films": [200, 210, 220, 60], "franchise_films": [20, 25, 40, 5]},
                           index=[2018, 2019, 2020, 2021])
    by_year["share"] = by_year["franchise_films"] / by_year["films"]
    fig = franchise_share_chart(by_year, "title", excluded_years=[2020], partial_years=[2021])
    ax = fig.axes[0]
    line = ax.lines[0]
    assert list(line.get_xdata()) == [2018, 2019, 2020]          # 2021 is not on the red line
    assert mcolors.to_hex(line.get_color()).lower() == HIGHLIGHT.lower()
    assert any("only 60 films" in t.get_text() for t in ax.texts)
    assert len(fig.axes[1].patches) == 4                          # one bar of films per year
    plt.close(fig)


def test_slate_chart_highlights_one_band_and_pales_thin_ones():
    s = pd.DataFrame({"studio_years": [500, 40, 10], "median_real_gross": [10e6, 90e6, 80e6],
                      "median_multiple": [1.4, 2.2, 1.8], "enough": [True, True, False]},
                     index=["1", "2-3", "4-6"])
    fig = slate_chart(s, "title", highlight="2-3")
    for ax in fig.axes:
        assert colours(ax) == [GREY.lower(), HIGHLIGHT.lower(), EMPTY.lower()]
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels[2].endswith("too few") and "40 studio-yrs" in labels[1]
    assert [t.get_text() for t in fig.axes[1].texts] == ["1.4x", "2.2x", "1.8x"]
    plt.close(fig)


# ---------- Epilogue ----------

def test_pitch_scorecard_chart_highlights_one_film_and_marks_both_lines():
    card = pd.DataFrame({"title": ["Big", "Small", "Odd"], "chance_logistic": [0.7, 0.4, 0.3],
                         "actual_multiple": [11.0, 700.0, 1.5]})
    fig = pitch_scorecard_chart(card, threshold=0.35, title="title", highlight="Small",
                                label_side={"Odd": "left"})
    ax = fig.axes[0]
    dots = [mcolors.to_hex(c.get_facecolor()[0]) for c in ax.collections]
    assert dots.count(HIGHLIGHT.lower()) == 1 and dots.count(GREY.lower()) == 2
    labels = {t.get_text() for t in ax.texts}
    assert "Small\n40% chance, earned 700x" in labels
    assert " called a hit above 35%" in labels and " 2.5x: hit" in labels
    odd = next(t for t in ax.texts if t.get_text().startswith("Odd"))
    assert odd.get_ha() == "right"                                  # labelled to the left
    assert ax.get_yscale() == "log"
    plt.close(fig)

