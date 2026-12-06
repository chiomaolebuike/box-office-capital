"""Tests for src/analysis.py, on the sample films and a few hand-made rows where the answer is known.

The sample (tests/fixtures/films_sample.csv) has six films, one per tier and two at $50-100M:
multiples 4.5, 1.5, 18.0, 2.5, 1.4 and 0.0004. Three are hits (>= 2.5) and one is a flop (< 1).
"""

from pathlib import Path

import pandas as pd
import pytest

from src.analysis import (
    MIN_CELL_FILMS,
    OTHER,
    best_bets,
    check_sql_matches,
    films_db,
    genre_popularity,
    genre_tier_grid,
    group_rare_genres,
    hit_label,
    hit_rate_sensitivity,
    numbers_only,
    outcome_spread,
    rank_correlation,
    rates,
    riskiest_bets,
    run_sql,
    sql_params,
    tier_summary,
    tiny_gross,
    with_tiers,
)
from src.clean import TIER_LABELS

SAMPLE = Path(__file__).parent / "fixtures" / "films_sample.csv"


@pytest.fixture
def films() -> pd.DataFrame:
    return pd.read_csv(SAMPLE)


def make_films(genres_and_multiples: list[tuple], tier: str = "$10-50M") -> pd.DataFrame:
    """Hand-made films: one per (genre, multiple), all in one tier unless the tuple gives one."""
    rows = []
    for i, item in enumerate(genres_and_multiples):
        genre, multiple, *rest = item
        rows.append({"tmdb_id": i, "primary_genre": genre, "gross_multiple": multiple,
                     "breakeven_flag": multiple >= 2.5, "budget_tier": rest[0] if rest else tier,
                     "real_budget": 20e6, "real_gross": 20e6 * multiple,
                     "worldwide_gross": 20e6 * multiple, "money_source": "the_numbers"})
    return pd.DataFrame(rows)


# ---------- helpers ----------

def test_with_tiers_orders_tiers_cheapest_first(films):
    tiers = with_tiers(films)["budget_tier"]
    assert list(tiers.cat.categories) == TIER_LABELS
    assert tiers.cat.ordered


def test_numbers_only_and_tiny_gross(films):
    assert set(numbers_only(films)["tmdb_id"]) == {101, 102, 104}
    assert list(tiny_gross(films)["tmdb_id"]) == []          # smallest gross is $20,000
    assert list(tiny_gross(films.assign(worldwide_gross=999))["tmdb_id"]) == list(films["tmdb_id"])


def test_hit_label():
    assert hit_label(2.5) == "hit_2.5x"
    assert hit_label(3) == "hit_3.0x"


# ---------- spread and rates ----------

def test_outcome_spread_percentiles():
    df = make_films([("Drama", m) for m in [1, 2, 3, 4, 5]])
    spread = outcome_spread(df, "primary_genre").loc["Drama"]
    assert spread["median"] == 3
    assert spread["p25"] == 2 and spread["p75"] == 4
    assert spread["p10"] == pytest.approx(1.4) and spread["p90"] == pytest.approx(4.6)
    assert spread["spread"] == pytest.approx(2.0)


def test_rates_counts_hits_at_2_5_and_flops_below_1():
    df = make_films([("Drama", 0.5), ("Drama", 1.0), ("Drama", 2.5), ("Drama", 3.0)])
    r = rates(df, "primary_genre").loc["Drama"]
    assert r["films"] == 4
    assert r["hit_rate"] == 0.5          # 2.5 counts as a hit
    assert r["flop_rate"] == 0.25        # 1.0 is not a flop


# ---------- Act I ----------

def test_tier_summary_on_sample(films):
    summary = tier_summary(films)
    assert list(summary.index) == TIER_LABELS                 # cheapest first
    assert summary["films"].sum() == 6
    mid = summary.loc["$50-100M"]                             # Sample Comedy (2.5) and Sample Sequel (0.0004)
    assert mid["films"] == 2
    assert mid["hit_rate"] == 0.5 and mid["flop_rate"] == 0.5
    assert mid["median_real_budget"] == pytest.approx((89_400_000 + 63_000_000) / 2)
    assert summary.loc["$200M+", "median_real_gross"] == 1_134_000_000


def test_hit_rate_sensitivity_matches_breakeven_flag(films):
    sens = hit_rate_sensitivity(films)
    assert list(sens.columns) == ["hit_2.0x", "hit_2.5x", "hit_3.0x"]
    assert sens.index[-1] == "All films"
    assert sens.loc["All films", "hit_2.5x"] == films["breakeven_flag"].mean() == 0.5
    assert sens.loc["All films", "hit_3.0x"] == pytest.approx(2 / 6)   # 4.5 and 18.0
    # A higher line can only lower the hit rate.
    assert (sens["hit_2.0x"] >= sens["hit_2.5x"]).all() and (sens["hit_2.5x"] >= sens["hit_3.0x"]).all()


def test_rank_correlation_is_rank_based():
    df = pd.DataFrame({"real_budget": [1, 2, 3, 4], "real_gross": [10, 20, 30, 1e9],
                       "gross_multiple": [4, 3, 2, 1]})
    corr = rank_correlation(df)
    assert corr["real_gross"] == pytest.approx(1.0)      # the outlier is just the top rank
    assert corr["gross_multiple"] == pytest.approx(-1.0)


# ---------- Act II ----------

def test_group_rare_genres_drops_missing_and_groups_small():
    df = make_films([("Drama", 1)] * 3 + [("War", 1)] + [(None, 1)])
    out = group_rare_genres(df, min_films=2)
    assert len(out) == 4                                  # the film with no genre is dropped
    assert out["genre"].value_counts().to_dict() == {"Drama": 3, OTHER: 1}


def test_genre_popularity_separates_films_made_from_returns():
    df = make_films([("Drama", 1.0)] * 150 + [("Horror", 5.0)] * 100 + [("War", 9.0)] * 3)
    pop = genre_popularity(df)
    assert list(pop.index) == ["Drama", "Horror", OTHER]  # most films first; War (3 films) is Other
    assert pop.loc["Drama", "popularity_rank"] == 1 and pop.loc["Drama", "returns_rank"] == 3
    assert pop.loc["Drama", "rank_gap"] == 2             # made most, earns least
    assert pop.loc["Horror", "median_multiple"] == 5.0


def test_genre_tier_grid_has_every_cell_and_marks_thin_ones():
    df = make_films([("Drama", 2.0)] * 120 + [("Drama", 0.5, "$200M+")] * 5 + [("Music", 3.0)] * 10)
    grid = genre_tier_grid(df)
    assert len(grid) == 2 * len(TIER_LABELS)              # Drama and Other, every tier
    assert list(grid.index.get_level_values("genre").unique()) == ["Drama", OTHER]
    assert grid.loc[("Drama", "$10-50M"), "films"] == 120
    assert grid.loc[("Drama", "$10-50M"), "enough"]
    assert grid.loc[("Drama", "$200M+"), "films"] == 5
    assert not grid.loc[("Drama", "$200M+"), "enough"]   # under MIN_CELL_FILMS
    assert grid.loc[("Drama", "Under $10M"), "films"] == 0
    assert pd.isna(grid.loc[("Drama", "Under $10M"), "median"])
    assert grid.loc[(OTHER, "$10-50M"), "films"] == 10    # Music grouped into Other
    assert MIN_CELL_FILMS == 30


# ---------- SQL ----------

def test_sql_tier_summary_matches_pandas(films):
    sql = run_sql(films_db(films), "01_budget_tier_summary.sql", sql_params())
    assert list(sql["budget_tier"]) == TIER_LABELS                 # cheapest first
    sens = hit_rate_sensitivity(films).drop(index="All films")
    pandas = tier_summary(films).join(sens).rename(columns={"hit_2.0x": "hit_2_0x", "hit_3.0x": "hit_3_0x"})
    assert check_sql_matches(sql, pandas, ["films", "hit_rate", "flop_rate", "hit_2_0x", "hit_3_0x"]) == 5


def test_sql_genre_queries_match_pandas():
    df = make_films([("Drama", 2.0)] * 120 + [("Drama", 0.5, "$200M+")] * 5
                    + [("Horror", 0.9)] * 100 + [("Music", 3.0)] * 10 + [(None, 1.0)])
    conn = films_db(with_tiers(df))
    columns = ["films", "hit_rate", "flop_rate"]
    pop = run_sql(conn, "02_genre_popularity.sql", sql_params())
    assert list(pop["genre"]) == ["Drama", "Horror", OTHER]
    assert check_sql_matches(pop, genre_popularity(df), columns) == 3
    risk = run_sql(conn, "03_genre_tier_risk.sql", sql_params())
    assert check_sql_matches(risk, genre_tier_grid(df), columns) == 4


def test_check_sql_matches_catches_a_difference(films):
    sql = run_sql(films_db(films), "01_budget_tier_summary.sql", sql_params())
    sql.loc[0, "flop_rate"] = 0.9
    with pytest.raises(AssertionError, match="differ"):
        check_sql_matches(sql, tier_summary(films), ["flop_rate"])


def test_best_and_riskiest_skip_thin_cells():
    df = make_films([("Drama", 2.0)] * 60 + [("Drama", 0.5)] * 40
                    + [("Drama", 9.0, "$200M+")] * 5          # high median, but only 5 films
                    + [("Drama", 0.1, "$100-200M")] * 5)      # all flops, but only 5 films
    grid = genre_tier_grid(df)
    assert list(best_bets(grid).index) == [("Drama", "$10-50M")]
    assert list(riskiest_bets(grid).index) == [("Drama", "$10-50M")]
    assert riskiest_bets(grid)["flop_rate"].iloc[0] == 0.4
