"""Tests for src/charts.py: the right bars, in the right colours, in the right order."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.charts import GREY, HIGHLIGHT, funnel_chart, ranked_bars  # noqa: E402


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
