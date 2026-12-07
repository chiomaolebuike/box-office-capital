"""Tests for src/features.py: the pre-release modelling table and its guards against leakage."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    EXCLUDED,
    FEATURE_LABELS,
    FEATURES,
    ID_COLUMNS,
    INDEPENDENT,
    MAJOR,
    MINI_MAJOR,
    TARGET,
    UNKNOWN,
    check_no_leakage,
    check_no_top_five,
    clean_runtime,
    feature_summary,
    genre_group,
    hit_rate_by,
    language_group,
    model_table,
    money_source,
    money_source_share,
    split_balance,
    split_by_money_source,
    studio_type,
    time_split,
)

SAMPLE = Path(__file__).parent / "fixtures" / "films_sample.csv"


@pytest.fixture
def films() -> pd.DataFrame:
    """The six sample films, with the films_clean columns the sample file leaves out."""
    df = pd.read_csv(SAMPLE)
    return df.assign(primary_company=["Walt Disney Pictures", "Lionsgate", None, "Tiny Films", "Paramount",
                                      "A24"],
                     runtime=[120, 0, 95, 101, 400, 88],
                     original_language=["en", "fr", "en", "ko", "en", None])


@pytest.fixture
def flags(films) -> pd.DataFrame:
    return pd.DataFrame({"tmdb_id": films["tmdb_id"], "is_franchise": films["tmdb_id"] == 106,
                         "reason": "test"})


@pytest.mark.parametrize("company, expected", [
    ("Walt Disney Pictures", MAJOR), ("Pixar", MAJOR), ("New Line Cinema", MAJOR),
    ("Universal Pictures UK", MAJOR), ("Columbia Pictures", MAJOR), ("Fox Searchlight Pictures", MAJOR),
    ("Lionsgate", MINI_MAJOR), ("Lions Gate Films", MINI_MAJOR), ("A24", MINI_MAJOR),
    ("Amazon Studios", MINI_MAJOR), ("Amazon MGM Studios", MINI_MAJOR),
    ("Pathé", MINI_MAJOR), ("Yash Raj Films", MINI_MAJOR),
    # music arms and lookalikes are not film studios of those groups
    ("Sony Music Entertainment (Japan)", INDEPENDENT), ("Columbia Records", INDEPENDENT),
    ("Warner Music Entertainment", INDEPENDENT), ("Shallow Focus", INDEPENDENT),
    ("Bona Fide Productions", INDEPENDENT), ("Shintoho Pictures", INDEPENDENT),
    ("BBC Film", INDEPENDENT), (None, UNKNOWN), ("  ", UNKNOWN),
])
def test_studio_type(company, expected):
    assert studio_type(company) == expected


def test_language_group():
    assert [language_group(c) for c in ["en", "hi", "ko", None]] == ["en", "hi", "other", UNKNOWN]


def test_clean_runtime_marks_unknown_and_implausible_values_missing():
    out = clean_runtime(pd.Series([0, 25, 40, 120, 300, 999]))
    assert out.isna().tolist() == [True, True, False, False, False, True]


def test_genre_group_groups_rare_genres_and_names_missing_ones():
    genres = pd.Series(["Drama"] * 3 + ["Western", None])
    assert genre_group(genres, min_films=2).tolist() == ["Drama"] * 3 + ["Other", UNKNOWN]


def test_model_table_has_only_ids_features_and_target(films, flags):
    t = model_table(films, flags)
    assert list(t.columns) == ID_COLUMNS + FEATURES + [TARGET]
    assert not set(t.columns) & set(EXCLUDED)


def test_model_table_drops_tiny_grosses_and_builds_each_feature(films, flags):
    films.loc[films["tmdb_id"] == 104, "worldwide_gross"] = 500       # under $1,000: a data error
    t = model_table(films, flags).set_index("tmdb_id")
    assert 104 not in t.index and len(t) == 5
    row = t.loc[101]
    assert row["log_real_budget"] == pytest.approx(np.log10(252_000_000))
    assert row["studio_type"] == MAJOR and row["language"] == "en"
    assert row["genre"] == "Other"                    # every sample genre is under 100 films
    assert t.loc[102, "runtime_missing"] and np.isnan(t.loc[102, "runtime"])   # 0 = unknown
    assert t.loc[105, "runtime_missing"]                                        # 400 minutes: an error
    assert t.loc[103, "studio_type"] == UNKNOWN and t.loc[106, "language"] == UNKNOWN
    assert t.loc[106, "is_franchise"] and not t.loc[101, "is_franchise"]
    assert t[TARGET].tolist() == films.set_index("tmdb_id").loc[t.index, "breakeven_flag"].tolist()


def test_model_table_needs_a_franchise_flag_for_every_film(films, flags):
    with pytest.raises(ValueError, match="no franchise flag"):
        model_table(films, flags.iloc[:3])


def test_top_five_are_refused_but_older_namesakes_are_kept(films, flags):
    namesake = films.assign(title=films["title"].where(films["tmdb_id"] != 101, "The Odyssey"))
    check_no_top_five(namesake)                                 # The Odyssey, 2019: a different film
    pitch = namesake.assign(release_year=namesake["release_year"].where(namesake["tmdb_id"] != 101, 2026))
    with pytest.raises(ValueError, match="The Odyssey"):
        model_table(pitch, flags)


def test_check_no_leakage_refuses_post_release_columns(films, flags):
    t = model_table(films, flags)
    check_no_leakage(t)
    with pytest.raises(ValueError, match="vote_count"):
        check_no_leakage(t.assign(vote_count=10))
    with pytest.raises(ValueError, match="gross_multiple"):
        check_no_leakage(t.assign(gross_multiple=1.0))


def test_excluded_columns_each_have_a_reason():
    assert {"popularity", "vote_count", "vote_average", "gross_multiple", "money_source"} <= set(EXCLUDED)
    assert all(len(reason) > 10 for reason in EXCLUDED.values())
    assert not set(FEATURES) & set(EXCLUDED)


def test_feature_summary_covers_every_feature(films, flags):
    s = feature_summary(model_table(films, flags))
    assert list(s.index) == FEATURES
    assert s.loc["runtime", "missing"] == pytest.approx(2 / 6)
    assert s.loc["is_franchise", "kind"] == "yes/no" and s.loc["genre", "kind"] == "categorical"
    assert (s["lowest_hit_rate"] <= s["highest_hit_rate"]).all()


# ---------- the train/test split ----------

def years_table(years: list[int], hits: list[bool]) -> pd.DataFrame:
    return pd.DataFrame({"tmdb_id": range(len(years)), "release_year": years, TARGET: hits})


def test_time_split_trains_on_the_past_and_holds_out_covid():
    t = years_table([2000, 2017, 2018, 2019, 2020, 2021, 2022, 2024],
                    [True, False, True, True, False, False, False, True])
    s = time_split(t)
    assert s["train"]["release_year"].tolist() == [2000, 2017]
    assert s["test"]["release_year"].tolist() == [2018, 2019, 2022, 2024]
    assert s["covid"]["release_year"].tolist() == [2020, 2021]
    assert s["train"]["release_year"].max() < s["test"]["release_year"].min()   # no future in training


def test_split_balance_reports_years_films_and_hit_rate():
    t = years_table([2000, 2001, 2017, 2018, 2019, 2020, 2022, 2023],
                    [True, False, False, True, True, False, False, True])
    b = split_balance(time_split(t))
    assert b.loc["train", "years"] == "2000-2001, 2017"
    assert b.loc["test", "years"] == "2018-2019, 2022-2023"
    assert b.loc["test"].films == 4 and b.loc["test"].hits == 3 and b.loc["test", "hit_rate"] == 0.75
    assert b.loc["covid", "years"] == "2020"


# ---------- looking at the table (#29) ----------

def test_every_feature_has_a_label():
    assert set(FEATURE_LABELS) == set(FEATURES)


def test_hit_rate_by_counts_films_and_hits_per_value():
    t = pd.DataFrame({"studio_type": ["Major", "Major", "Independent"], TARGET: [True, False, False]})
    r = hit_rate_by(t, "studio_type")
    assert r.loc["Major"].tolist() == [2, 0.5] and r.loc["Independent"].tolist() == [1, 0.0]


def money_films() -> pd.DataFrame:
    return pd.DataFrame({"tmdb_id": [1, 2, 3, 4], "money_source": ["the_numbers", "tmdb", "tmdb", "the_numbers"]})


def test_money_source_follows_the_rows_of_the_part():
    part = pd.DataFrame({"tmdb_id": [4, 2]}, index=[10, 11])
    s = money_source(part, money_films())
    assert s.to_dict() == {10: "the_numbers", 11: "tmdb"}


def test_money_source_share_per_set():
    splits = {"train": pd.DataFrame({"tmdb_id": [1, 2, 3]}), "test": pd.DataFrame({"tmdb_id": [4]})}
    share = money_source_share(splits, money_films())
    assert share.loc["tmdb", "train"] == 2 / 3 and share.loc["the_numbers", "test"] == 1.0


def test_split_by_money_source_keeps_every_film_once():
    part = pd.DataFrame({"tmdb_id": [1, 2, 3, 4]})
    halves = split_by_money_source(part, money_films(), "test")
    assert list(halves) == ["test, money from The Numbers", "test, money from TMDB"]
    assert halves["test, money from The Numbers"]["tmdb_id"].tolist() == [1, 4]
    assert halves["test, money from TMDB"]["tmdb_id"].tolist() == [2, 3]
