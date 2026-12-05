"""Tests for src/profile.py."""

import numpy as np
import pandas as pd

from src.profile import PROFILE_COLUMNS, column_type, profile_table


def films():
    return pd.DataFrame({
        "tmdb_id": [1, 2, 3, 4],
        "budget": [1.5e6, 2e8, np.nan, 3e6],          # whole dollars, stored as float
        "gross_multiple": [0.5, 2.25, 1.0, np.nan],
        "runtime": [90.0, np.nan, 120.0, 100.0],      # integers with a gap, as read from CSV
        "title": ["Heat", "Signs", "Heat", None],
        "breakeven_flag": [True, False, True, True],
        "released": pd.to_datetime(["2000-01-01", "2024-12-31", None, "2010-06-01"]),
    })


def test_one_row_per_column_in_order():
    out = profile_table(films())
    assert out.columns.tolist() == PROFILE_COLUMNS
    assert out["column"].tolist() == films().columns.tolist()


def test_types():
    out = profile_table(films()).set_index("column")["type"]
    assert out.to_dict() == {"tmdb_id": "integer", "budget": "integer", "gross_multiple": "number",
                             "runtime": "integer",
                             "title": "text", "breakeven_flag": "boolean", "released": "date"}


def test_missing_share_is_a_percentage():
    out = profile_table(films()).set_index("column")["missing_pct"]
    assert out["tmdb_id"] == 0.0
    assert out["budget"] == 25.0
    assert out["title"] == 25.0


def test_numbers_and_dates_get_a_range_text_gets_an_example():
    out = profile_table(films()).set_index("column")
    assert (out.loc["budget", "min"], out.loc["budget", "max"]) == (1.5e6, 2e8)
    assert out.loc["released", "max"] == pd.Timestamp("2024-12-31")
    assert pd.isna(out.loc["budget", "example"])
    assert out.loc["title", "example"] == "Heat"
    assert pd.isna(out.loc["title", "min"])
    assert out.loc["breakeven_flag", "example"]                    # most common value: True


def test_unique_counts_ignore_missing_values():
    out = profile_table(films()).set_index("column")["unique"]
    assert out["title"] == 2
    assert out["budget"] == 3


def test_booleans_read_back_from_csv_as_objects():
    assert column_type(pd.Series([True, False, None], dtype=object)) == "boolean"


def test_an_all_missing_column():
    row = profile_table(pd.DataFrame({"b": [np.nan, np.nan]})).iloc[0]
    assert row["missing_pct"] == 100.0 and row["unique"] == 0
    assert pd.isna(row["min"]) and pd.isna(row["example"])


def test_an_empty_table():
    row = profile_table(pd.DataFrame({"a": pd.Series([], dtype=float)})).iloc[0]
    assert row["missing_pct"] == 0.0 and row["unique"] == 0


def test_whole_numbers_stay_whole():
    out = profile_table(pd.DataFrame({"year": [2000, 2024], "share": [0.25, 0.5]})).set_index("column")
    assert repr(out.loc["year", "min"]) == "2000" or str(out.loc["year", "min"]) == "2000"
    assert out.loc["share", "max"] == 0.5
    assert out["unique"].dtype == int and out["missing_pct"].dtype == float
