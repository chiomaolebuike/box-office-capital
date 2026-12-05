"""Tests for src/clean.py, each on a few hand-made rows where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from scripts.validate_processed import validate
from src.clean import (
    TMDB_COLUMNS,
    accepted_matches,
    add_metrics,
    adjust_for_inflation,
    apply_rules,
    build,
    check_columns,
    choose_money_source,
    dropped_rows,
    first_item,
    funnel,
    join_sources,
    load_films,
    load_numbers,
    load_tmdb,
    normalise,
    numbers_key,
    pipeline_stages,
    to_money,
    zeros_to_missing,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Spider-Man: No Way Home", "spider man no way home"),
        ("Amélie", "amelie"),
        ("  The Odyssey ", "odyssey"),
        (None, ""),
    ],
)
def test_normalise(title, expected):
    assert normalise(title) == expected


def test_numbers_key_is_title_and_date():
    keys = numbers_key(pd.Series(["The Lion King", "Dune"]),
                       pd.Series([pd.Timestamp("2019-07-19"), pd.NaT]))
    assert keys.iloc[0] == "lion king|2019-07-19"
    assert pd.isna(keys.iloc[1])  # no release date, no key


def test_first_item():
    assert first_item("Action, Adventure") == "Action"
    assert first_item(None) is None
    assert first_item("") is None


def test_zeros_and_negatives_become_missing():
    df = pd.DataFrame({"budget": [0, 5_000_000, -12]})
    assert zeros_to_missing(df, ["budget"])["budget"].isna().tolist() == [True, False, True]


def test_to_money_reads_dollar_text():
    out = to_money(pd.Series(["$35,000,000", "$0", "", None, "n/a"]))
    assert out.iloc[0] == 35_000_000
    assert out.iloc[1] == 0
    assert out.iloc[2:].isna().all()
    assert to_money(pd.Series([1, 2])).tolist() == [1.0, 2.0]


def test_check_columns_names_what_is_missing():
    with pytest.raises(ValueError, match="revenue"):
        check_columns(["id", "title"], ["id", "title", "revenue"], "tmdb.csv")


def test_load_numbers_handles_the_numbers_website_format(tmp_path):
    path = tmp_path / "numbers.csv"
    pd.DataFrame({
        "Release Date": ["Dec 18, 2009", "Jun 11, 2004"],
        "Movie": ["Avatar", "Garfield: The Movie"],
        "Production Budget": ["$237,000,000", "$50,000,000"],
        "Domestic Gross": ["$749,766,139", "$0"],
        "Worldwide Gross": ["$2,923,706,026", "$208,094,550"],
    }).to_csv(path, index=False)
    df = load_numbers(path)
    assert df["release_year"].tolist() == [2009, 2004]
    assert df["numbers_key"].tolist() == ["avatar|2009-12-18", "garfield the movie|2004-06-11"]
    assert df.loc[0, "tn_budget"] == 237_000_000
    assert pd.isna(df.loc[1, "tn_domestic_gross"])  # $0 means unknown


def test_load_tmdb_keeps_released_films_in_window(tmp_path):
    path = tmp_path / "tmdb.csv"
    rows = pd.DataFrame({c: ["x"] * 3 for c in TMDB_COLUMNS})
    rows["id"] = [1, 2, 3]
    rows["status"] = ["Released", "Released", "Rumored"]
    rows["release_date"] = ["2010-05-01", "1995-01-01", "2012-01-01"]
    rows["vote_count"] = 0  # extra columns in the real file are ignored
    rows.to_csv(path, index=False)
    assert load_tmdb(path)["tmdb_id"].tolist() == [1]


def test_load_tmdb_window_is_2000_to_2024(tmp_path):
    path = tmp_path / "tmdb.csv"
    rows = pd.DataFrame({c: ["x"] * 4 for c in TMDB_COLUMNS})
    rows["id"] = [1, 2, 3, 4]
    rows["status"] = "Released"
    rows["release_date"] = ["1999-12-31", "2000-01-01", "2024-12-31", "2025-01-01"]
    rows.to_csv(path, index=False)
    assert load_tmdb(path)["tmdb_id"].tolist() == [2, 3]


def test_load_tmdb_fails_clearly_on_wrong_file(tmp_path):
    path = tmp_path / "tmdb_5000_movies.csv"
    pd.DataFrame({"id": [1], "title": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing column"):
        load_tmdb(path)


def tmdb_rows():
    return pd.DataFrame({
        "tmdb_id": [1, 2, 3, 4],
        "title": ["Big Bet", "Small Win", "No Money", "Tiny Typo"],
        "release_year": pd.array([2019, 2022, 2015, 2010], dtype="Int64"),
        "release_month": pd.array([7, 5, 3, 1], dtype="Int64"),
        "budget": [180_000_000, 750_000, 0, 30],
        "revenue": [700_000_000, 400_000_000, 0, 90],
        "runtime": [140, 95, 100, 90],
        "original_language": ["en"] * 4,
        "genres": ["Action, Adventure", "Horror", "Drama", "Comedy"],
        "production_companies": ["Studio A, Studio B", "Indie C", None, "Studio D"],
    })


def numbers_rows():
    return pd.DataFrame({
        "title": ["BIG BET!", "Unrelated Film", "Tiny Typo"],
        "numbers_key": ["big bet|2019-07-01", "unrelated film|2019-03-01", "tiny typo|2010-01-15"],
        "release_year": pd.array([2019, 2019, 2010], dtype="Int64"),
        "tn_budget": [200_000_000, 10_000_000, 5_000_000],
        "tn_domestic_gross": [300_000_000, 5_000_000, np.nan],
        "tn_worldwide_gross": [800_000_000, 9_000_000, np.nan],  # Tiny Typo: gross unknown
    })


def matches_rows():
    """What match_films.py writes: links by numbers_key <-> tmdb_id, sorted into bands."""
    return pd.DataFrame({
        "numbers_key": ["big bet|2019-07-01", "tiny typo|2010-01-15", "unrelated film|2019-03-01"],
        "tmdb_id": [1, 4, 3],
        "band": ["auto", "auto", "review"],
    })


def test_join_uses_matches_on_tmdb_id():
    joined = join_sources(tmdb_rows(), numbers_rows(), matches_rows())
    assert joined["matched"].tolist() == [True, False, False, True]
    assert joined.loc[0, "tn_budget"] == 200_000_000
    assert joined.loc[0, "numbers_key"] == "big bet|2019-07-01"


def test_join_ignores_review_matches():
    joined = join_sources(tmdb_rows(), numbers_rows(), matches_rows())
    assert not joined.loc[joined["tmdb_id"] == 3, "matched"].item()  # band "review"


def test_two_films_with_the_same_title_and_year_both_survive():
    # Two different films called "Unforgettable" released in 2016: the old title + year
    # join kept only one of them. Joining on tmdb_id keeps both, each with its own money.
    tmdb = tmdb_rows().iloc[:2].assign(
        tmdb_id=[101, 102], title=["Unforgettable", "Unforgettable"],
        release_year=pd.array([2016, 2016], dtype="Int64"))
    numbers = pd.DataFrame({
        "title": ["Unforgettable", "Unforgettable"],
        "numbers_key": ["unforgettable|2016-04-21", "unforgettable|2016-12-02"],
        "release_year": pd.array([2016, 2016], dtype="Int64"),
        "tn_budget": [12_000_000, 3_000_000],
        "tn_domestic_gross": [np.nan, 1_000_000],
        "tn_worldwide_gross": [20_000_000, 4_000_000],
    })
    matches = pd.DataFrame({"numbers_key": numbers["numbers_key"], "tmdb_id": [101, 102],
                            "band": ["auto", "auto"]})
    out = apply_rules(choose_money_source(join_sources(tmdb, numbers, matches)))
    assert out["tmdb_id"].tolist() == [101, 102]
    assert out["budget"].tolist() == [12_000_000, 3_000_000]


def test_accepted_matches_rejects_a_film_linked_twice():
    matches = pd.DataFrame({"numbers_key": ["a|2019-01-01", "b|2019-01-01"],
                            "tmdb_id": [7, 7], "band": ["auto", "auto"]})
    with pytest.raises(ValueError, match="tmdb_id"):
        accepted_matches(matches)


def test_join_fails_if_matches_are_stale():
    matches = pd.DataFrame({"numbers_key": ["gone|2019-01-01"], "tmdb_id": [1], "band": ["auto"]})
    with pytest.raises(ValueError, match="Rerun src/match_films.py"):
        join_sources(tmdb_rows(), numbers_rows(), matches)


def test_the_numbers_wins_for_money():
    df = choose_money_source(join_sources(tmdb_rows(), numbers_rows(), matches_rows()))
    assert df.loc[0, "budget"] == 200_000_000  # from The Numbers
    assert df.loc[0, "money_source"] == "the_numbers"
    assert df.loc[1, "budget"] == 750_000  # unmatched: TMDB fills the gap
    assert df.loc[1, "money_source"] == "tmdb"


def test_matched_film_never_takes_tmdb_money():
    # Tiny Typo is matched, but The Numbers has no gross: it stays unknown, not TMDB's $90.
    df = choose_money_source(join_sources(tmdb_rows(), numbers_rows(), matches_rows()))
    row = df[df["tmdb_id"] == 4].iloc[0]
    assert row["money_source"] == "the_numbers"
    assert row["budget"] == 5_000_000
    assert pd.isna(row["worldwide_gross"])


def test_rules_drop_unknown_and_implausible_budgets():
    df = apply_rules(choose_money_source(join_sources(tmdb_rows(), numbers_rows(), matches_rows())))
    assert df["tmdb_id"].tolist() == [1, 2]  # 3 has no money, 4 has no known gross


def test_inflation_uses_2024_dollars():
    cpi = pd.Series({2010: 200.0, 2024: 300.0, 2026: 330.0})
    df = pd.DataFrame({"release_year": [2010, 2024], "budget": [100.0, 100.0],
                       "worldwide_gross": [200.0, 200.0]})
    out = adjust_for_inflation(df, cpi)
    assert out["real_budget"].tolist() == [150.0, 100.0]  # 2024 base, not the latest year


def test_inflation_fails_without_2024_cpi():
    cpi = pd.Series({2010: 200.0, 2023: 290.0})
    df = pd.DataFrame({"release_year": [2010], "budget": [1.0], "worldwide_gross": [1.0]})
    with pytest.raises(ValueError, match="2024"):
        adjust_for_inflation(df, cpi)


def test_metrics():
    df = pd.DataFrame({
        "budget": [100.0, 100.0], "worldwide_gross": [250.0, 249.0],
        "domestic_gross": [100.0, np.nan], "real_budget": [5e6, 250e6],
    })
    out = add_metrics(df)
    assert out["breakeven_flag"].tolist() == [True, False]
    assert out["budget_tier"].astype(str).tolist() == ["Under $10M", "$200M+"]
    assert out.loc[0, "domestic_share"] == 0.4


def test_full_pipeline_output_passes_validation():
    cpi = pd.Series({2010: 218.0, 2015: 237.0, 2019: 255.7, 2022: 292.7, 2024: 313.7})
    films = build(tmdb_rows(), numbers_rows(), matches_rows(), cpi)
    assert len(films) == 2
    assert validate(films) == []


def tmdb_all_rows():
    """Every TMDB film, as read_tmdb returns it: tmdb_rows() plus one too old and one unreleased."""
    extra = tmdb_rows().iloc[:2].assign(tmdb_id=[5, 6], title=["Too Old", "Not Out"],
                                        release_year=pd.array([1995, 2020], dtype="Int64"))
    rows = pd.concat([tmdb_rows(), extra], ignore_index=True)
    return rows.assign(status=["Released"] * 5 + ["Rumored"])


def test_funnel_counts_films_after_each_step():
    stages = pipeline_stages(tmdb_all_rows(), numbers_rows(), matches_rows())
    out = funnel(stages)
    assert out["step"].tolist() == ["TMDB, all films", "Released 2000–2024", "Known budget and gross",
                                    "Budget ≥ $10K", "Final table"]
    assert out["films"].tolist() == [6, 4, 2, 2, 2]
    assert pd.isna(out.loc[0, "matched"])               # no matching before the window
    assert out["matched"].iloc[1:].tolist() == [2, 1, 1, 1]
    assert (out["matched"] + out["not_matched"]).iloc[1:].tolist() == out["films"].iloc[1:].tolist()


def test_funnel_ends_at_the_size_of_the_built_table():
    cpi = pd.Series({2010: 218.0, 2015: 237.0, 2019: 255.7, 2022: 292.7, 2024: 313.7})
    stages = pipeline_stages(tmdb_all_rows(), numbers_rows(), matches_rows())
    built = build(tmdb_rows(), numbers_rows(), matches_rows(), cpi)
    assert funnel(stages)["films"].iloc[-1] == len(built)


def test_dropped_rows_shows_what_a_step_removed():
    stages = pipeline_stages(tmdb_all_rows(), numbers_rows(), matches_rows())
    assert set(dropped_rows(stages, "Released 2000–2024")["title"]) == {"Too Old", "Not Out"}
    # No Money (no figures) and Tiny Typo (matched, but The Numbers has no gross)
    assert set(dropped_rows(stages, "Known budget and gross")["title"]) == {"No Money", "Tiny Typo"}
    assert dropped_rows(stages, "Budget ≥ $10K").empty


def test_load_films_orders_budget_tiers(tmp_path):
    path = tmp_path / "films_clean.csv"
    pd.DataFrame({"tmdb_id": [1, 2], "budget_tier": ["$200M+", "Under $10M"]}).to_csv(path, index=False)
    tiers = load_films(path)["budget_tier"]
    assert tiers.cat.ordered and tiers.min() == "Under $10M"
