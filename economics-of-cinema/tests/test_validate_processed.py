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
