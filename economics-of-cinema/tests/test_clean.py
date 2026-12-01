"""Tests for src/clean.py, each on a few hand-made rows where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from scripts.validate_processed import validate
from src.clean import (
    TMDB_COLUMNS,
    add_metrics,
    apply_rules,
    build,
    check_columns,
    choose_money_source,
    first_item,
    join_sources,
    load_numbers,
    load_tmdb,
    title_key,
    to_money,
    zeros_to_missing,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Spider-Man: No Way Home", "spidermannowayhome"),
        ("Amélie", "amelie"),
        ("  The Odyssey ", "theodyssey"),
        (None, ""),
    ],
)
def test_title_key(title, expected):
    assert title_key(title) == expected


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
        "title": ["BIG BET!", "Unrelated Film"],
        "release_year": pd.array([2019, 2019], dtype="Int64"),
        "tn_budget": [200_000_000, 10_000_000],
        "tn_domestic_gross": [300_000_000, 5_000_000],
        "tn_worldwide_gross": [800_000_000, 9_000_000],
    })


def test_join_matches_on_title_key_and_year():
    joined = join_sources(tmdb_rows(), numbers_rows())
    assert joined["matched"].tolist() == [True, False, False, False]
    assert joined.loc[0, "tn_budget"] == 200_000_000


def test_the_numbers_wins_for_money():
    df = choose_money_source(join_sources(tmdb_rows(), numbers_rows()))
    assert df.loc[0, "budget"] == 200_000_000  # from The Numbers
    assert df.loc[0, "money_source"] == "the_numbers"
    assert df.loc[1, "budget"] == 750_000  # TMDB fills the gap
    assert df.loc[1, "money_source"] == "tmdb"


def test_rules_drop_unknown_and_implausible_budgets():
    df = apply_rules(choose_money_source(join_sources(tmdb_rows(), numbers_rows())))
    assert df["tmdb_id"].tolist() == [1, 2]  # 3 has no money, 4 has a $30 budget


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
    cpi = pd.Series({2010: 218.0, 2015: 237.0, 2019: 255.7, 2022: 292.7, 2026: 330.0})
    films = build(tmdb_rows(), numbers_rows(), cpi)
    assert len(films) == 2
    assert validate(films) == []
