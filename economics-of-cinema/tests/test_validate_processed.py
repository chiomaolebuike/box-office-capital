"""Tests for scripts/validate_processed.py, run on a small known sample."""

from pathlib import Path

import pandas as pd
import pytest

from scripts.validate_processed import validate

SAMPLE = Path(__file__).parent / "fixtures" / "films_sample.csv"


@pytest.fixture
def films() -> pd.DataFrame:
    return pd.read_csv(SAMPLE)


def test_clean_sample_passes(films):
    assert validate(films) == []


def test_missing_column_is_caught(films):
    errors = validate(films.drop(columns=["budget_tier"]))
    assert errors and "budget_tier" in errors[0]


def test_duplicate_film_is_caught(films):
    doubled = pd.concat([films, films.head(1)])
    assert any("duplicate" in e for e in validate(doubled))


def test_tiny_budget_is_caught(films):
    films.loc[0, "budget"] = 200  # a budget entered in millions by mistake
    assert any("under $10,000" in e for e in validate(films))


def test_year_out_of_range_is_caught(films):
    films.loc[0, "release_year"] = 1995
    assert any("release year" in e for e in validate(films))


def test_wrong_multiple_is_caught(films):
    films.loc[1, "gross_multiple"] = 9.9
    assert any("gross_multiple" in e for e in validate(films))


def test_wrong_breakeven_flag_is_caught(films):
    films.loc[1, "breakeven_flag"] = True  # multiple is 1.5, so this should be False
    assert any("breakeven_flag" in e for e in validate(films))


def test_empty_key_value_is_caught(films):
    films.loc[2, "title"] = None
    assert any("'title'" in e for e in validate(films))


def test_rules_match_the_pipeline():
    from scripts import validate_processed as v
    from src import clean

    assert (v.FIRST_YEAR, v.LAST_YEAR) == (clean.FIRST_YEAR, clean.LAST_YEAR) == (2000, 2024)
    assert v.BASE_YEAR == clean.BASE_YEAR == 2024
    assert v.MIN_BUDGET == clean.MIN_BUDGET
    assert v.BREAKEVEN_MULTIPLE == clean.BREAKEVEN_MULTIPLE


def test_film_after_2024_is_caught(films):
    films.loc[0, "release_year"] = 2025
    assert any("outside 2000-2024" in e for e in validate(films))


@pytest.mark.parametrize("column", ["budget", "worldwide_gross", "domestic_gross"])
def test_zero_money_is_caught(films, column):
    films.loc[0, column] = 0
    assert any(f"0 or less in '{column}'" in e for e in validate(films))


def test_unknown_money_source_is_caught(films):
    films.loc[0, "money_source"] = "imdb"
    assert any("money_source" in e and "imdb" in e for e in validate(films))


def test_missing_real_gross_is_caught(films):
    errors = validate(films.drop(columns=["real_gross"]))
    assert errors and "real_gross" in errors[0]


def test_money_in_latest_year_dollars_is_caught(films):
    # The old bug: restating money in the CPI file's last year (2026) instead of 2024.
    for column in ("real_budget", "real_gross"):
        films[column] = (films[column] * 1.06).round(0)
    assert any("must be in 2024 dollars" in e for e in validate(films))


def test_two_inflation_factors_in_one_year_is_caught(films):
    films.loc[films["release_year"] == 2019, "real_gross"] = films["worldwide_gross"] * 1.5
    assert any("inflation factor within year(s) [2019]" in e for e in validate(films))


def test_rounding_of_small_grosses_is_not_an_error(films):
    films.loc[5, ["worldwide_gross", "real_gross"]] = [3, 4]     # $3 x 1.26 rounds to $4
    films.loc[5, "gross_multiple"] = 3 / 50_000_000
    assert validate(films) == []
