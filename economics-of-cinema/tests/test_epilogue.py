import numpy as np
import pandas as pd
import pytest

from src.analysis import OTHER
from src.epilogue import (
    SCORECARD_COLUMNS,
    TOP_FIVE_COLUMNS,
    final_model,
    history,
    load_top_five,
    outcomes,
    pitch_table,
    pushes,
    real_money,
    score_pitches,
    scorecard,
    top_pushes,
    typical_chance,
)
from src.features import FEATURES, MAJOR, MINI_MAJOR, TARGET, TOP_FIVE

CPI = pd.Series({2020: 260.0, 2024: 312.0, 2026: 330.0})


@pytest.fixture
def hand() -> pd.DataFrame:
    """Two hand-entered films, as in data/manual/top_five.csv."""
    return pd.DataFrame({
        "title": ["Big Sequel", "Tiny Original"],
        "tmdb_id": [1, 2],
        "release_date": pd.to_datetime(["2026-07-31", "2020-03-20"]),
        "genre": ["Action", "Western"],
        "runtime": [140, 0],
        "original_language": ["en", "fr"],
        "primary_company": ["Amazon MGM Studios", "Columbia Pictures"],
        "is_franchise": [True, False],
        "budget": [200e6, 1e6],
        "worldwide_gross": [400e6, 30e6],
        "checked": ["2026-12-07"] * 2,
        "source": ["https://example.org/1", "https://example.org/2"],
    })


@pytest.fixture
def table() -> pd.DataFrame:
    """A small made-up modelling table, 2000-2024, where franchise films hit more often."""
    rng = np.random.default_rng(1)
    n = 800
    franchise = rng.random(n) < 0.3
    t = pd.DataFrame({
        "tmdb_id": range(n), "title": [f"film {i}" for i in range(n)],
        "release_year": rng.integers(2000, 2025, n),
        "log_real_budget": rng.normal(7, 0.5, n), "runtime": rng.normal(105, 15, n),
        "genre": rng.choice(["Drama", "Action", OTHER], n), "release_month": rng.integers(1, 13, n),
        "studio_type": rng.choice(["Independent", "Major", "Mini-major"], n),
        "language": rng.choice(["en", "fr"], n), "is_franchise": franchise,
    })
    t["runtime_missing"] = False
    t[TARGET] = rng.random(n) < np.where(franchise, 0.6, 0.25)
    return t


def test_real_money_restates_in_2024_dollars():
    money = real_money(pd.Series([100.0, 100.0]), pd.Series([2024, 2026]), CPI)
    assert money.tolist() == pytest.approx([100.0, 100 * 312 / 330])
    with pytest.raises(ValueError, match="2019"):
        real_money(pd.Series([1.0]), pd.Series([2019]), CPI)


def test_pitch_table_builds_features_by_the_training_rules(hand):
    p = pitch_table(hand, CPI, known_genres={"Action", "Drama"})
    assert list(p.columns) == ["tmdb_id", "title", "release_year"] + FEATURES
    big, tiny = p.iloc[0], p.iloc[1]
    assert big["studio_type"] == MINI_MAJOR and tiny["studio_type"] == MAJOR
    assert big["genre"] == "Action" and tiny["genre"] == OTHER          # Western: never its own group
    assert tiny["runtime_missing"] and np.isnan(tiny["runtime"])          # 0 minutes = unknown
    assert big["release_month"] == 7 and tiny["release_year"] == 2020
    assert big["log_real_budget"] == pytest.approx(np.log10(200e6 * 312 / 330))
    assert big["is_franchise"] and not tiny["is_franchise"]


def test_outcomes_use_the_hit_line(hand):
    o = outcomes(hand.assign(worldwide_gross=[400e6, 2.5e6]))
    assert o["actual_multiple"].tolist() == [2.0, 2.5]
    assert o["actual_hit"].tolist() == [False, True]                     # 2.5x exactly is a hit


def test_history_leaves_out_the_covid_years(table):
    assert not history(table)["release_year"].isin([2020, 2021]).any()
    assert len(history(table)) == (~table["release_year"].isin([2020, 2021])).sum()


def test_scores_and_pushes_agree_with_the_model(table, hand):
    model = final_model(table, c=1.0)
    p = pitch_table(hand, CPI, known_genres=set(table["genre"]))
    scores = score_pitches({"logistic": model}, p, threshold=0.4)
    chance = model.predict_proba(p[FEATURES])[:, 1]
    assert scores["logistic"].tolist() == pytest.approx(chance)
    assert scores["called_hit"].tolist() == list(chance >= 0.4)

    m = pushes(model, p)
    assert list(m.columns) == FEATURES and list(m.index) == ["Big Sequel", "Tiny Original"]
    typical = typical_chance(model)
    odds = m.prod(axis=1).to_numpy() * typical / (1 - typical)
    assert odds == pytest.approx(chance / (1 - chance))                  # the pushes explain the score
    assert m.loc["Big Sequel", "is_franchise"] > 1                       # built into the fixture
    assert m.loc["Tiny Original", "is_franchise"] == 1                   # not a franchise: no push


def test_top_pushes_names_the_biggest_moves_either_way():
    m = pd.DataFrame({"a": [2.0], "b": [0.25], "c": [1.1]}, index=["Film"])
    assert top_pushes(m, {"a": "Budget"}, n=2)["Film"] == "b x0.25, Budget x2.00"


def test_the_hand_entered_file_has_the_five_films_with_sources():
    films = load_top_five()
    assert set(TOP_FIVE_COLUMNS) <= set(films.columns)
    assert sorted(films["title"]) == sorted(TOP_FIVE)
    assert films["source"].str.startswith("https://").all()
    assert (films["budget"] > 0).all() and (films["worldwide_gross"] > 0).all()


def test_scorecard_lines_up_scores_outcomes_and_reasons(table, hand):
    model = final_model(table, c=1.0)
    p = pitch_table(hand, CPI, known_genres=set(table["genre"]))
    scores = score_pitches({"chance_logistic": model, "chance_boosting": model}, p, threshold=0.4)
    shuffled = scores.iloc[::-1]                                  # order must not matter
    card = scorecard(hand, shuffled, pushes(model, p), {"is_franchise": "Franchise film"})
    assert list(card.columns) == SCORECARD_COLUMNS
    big = card.set_index("title").loc["Big Sequel"]
    assert big["budget"] == 200e6 and big["actual_multiple"] == 2.0 and not big["actual_hit"]
    assert big["chance_logistic"] == pytest.approx(scores.set_index("title").loc["Big Sequel", "chance_logistic"])
    assert "Franchise film x" in big["why"]
