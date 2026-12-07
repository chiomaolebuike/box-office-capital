"""Tests for the matching rules in src/match_films.py, on small in-memory tables."""

import pandas as pd

from src.match_films import (
    candidates,
    one_to_one,
    prepare_numbers,
    prepare_tmdb,
    score,
    suggest_candidates,
    year_gap_matches,
)


def numbers(*films):
    """(title, release date, budget) -> The Numbers, as clean.load_numbers returns it."""
    titles, dates, budgets = zip(*films)
    dates = pd.to_datetime(list(dates))
    return prepare_numbers(pd.DataFrame({
        "title": titles, "release_date": dates,
        "release_year": pd.array(dates.year, dtype="Int64"),
        "tn_budget": budgets, "tn_domestic_gross": 1e6, "tn_worldwide_gross": 2e6,
    }))


def tmdb(*films):
    """(id, title, release date, budget[, votes]) -> a TMDB table."""
    rows = [f if len(f) == 5 else (*f, 100) for f in films]
    ids, titles, dates, budgets, votes = zip(*rows)
    return prepare_tmdb(pd.DataFrame({
        "id": ids, "imdb_id": [f"tt{i:07d}" for i in ids], "title": titles,
        "original_title": titles, "release_date": dates, "budget": budgets,
        "revenue": 0, "vote_count": votes,
    }))


def run(num, tm):
    """The rule-based passes, as main() runs them, before hand decisions."""
    first = one_to_one(score(candidates(num, tm), num, tm))
    return first, year_gap_matches(first, num, tm)


# ---- pass 5: year_gap --------------------------------------------------------

def test_year_gap_recovers_a_late_us_release():
    num = numbers(("Ne le dis à personne", "2008-07-02", 18.5e6))
    tm = tmdb((1, "Ne le dis à personne", "2006-11-01", 11.7e6))
    first, gap = run(num, tm)
    assert first.empty
    assert gap["id"].tolist() == [1]
    assert gap.iloc[0][["match_type", "band", "review_reason"]].tolist() == ["year_gap", "auto", ""]


def test_year_gap_without_a_budget_to_confirm_goes_to_review():
    num = numbers(("High Tension", "2005-06-10", 2.85e6))
    tm = tmdb((1, "High Tension", "2003-06-18", 0))
    _, gap = run(num, tm)
    assert gap.iloc[0][["band", "review_reason"]].tolist() == ["review", "no TMDB budget to confirm"]


def test_year_gap_with_budgets_that_disagree_goes_to_review():
    num = numbers(("Paranormal Activity", "2009-09-25", 450_000))
    tm = tmdb((1, "Paranormal Activity", "2007-10-14", 15_000))
    _, gap = run(num, tm)
    assert gap.iloc[0]["band"] == "review"


def test_year_gap_with_another_candidate_goes_to_review():
    num = numbers(("Frankenstein", "1994-11-04", 45e6))
    tm = tmdb((1, "Frankenstein", "1992-01-01", 45e6), (2, "Frankenstein", "1991-01-01", 1e6))
    _, gap = run(num, tm)
    assert gap.iloc[0][["id", "band", "review_reason"]].tolist() == [
        1, "review", "other candidates 2-3 years apart"]


def test_year_gap_never_takes_a_tmdb_film_already_matched():
    num = numbers(("Heat", "1995-12-15", 60e6), ("Heat", "1997-03-01", 60e6))
    tm = tmdb((1, "Heat", "1995-12-15", 60e6))
    first, gap = run(num, tm)
    assert first["id"].tolist() == [1]          # the 1995 film keeps it
    assert gap.empty


def test_year_gap_ignores_gaps_over_three_years():
    num = numbers(("Akira", "1992-01-01", 8e6))
    tm = tmdb((1, "Akira", "1988-07-16", 8e6))
    first, gap = run(num, tm)
    assert first.empty and gap.empty


def test_year_gap_leaves_films_matched_by_earlier_passes_alone():
    num = numbers(("Signs", "2002-08-02", 72e6))
    tm = tmdb((1, "Signs", "2002-08-02", 72e6), (2, "Signs", "2000-01-01", 72e6))
    first, gap = run(num, tm)
    assert first["id"].tolist() == [1] and gap.empty


# ---- suggestions for unmatched films ---------------------------------------

def test_suggestions_rank_the_right_film_first():
    num = numbers(("Dr. Seuss’ The Grinch", "2018-11-09", 75e6), ("Tiny Film", "2018-01-01", 1e5))
    tm = tmdb((1, "The Grinch", "2018-11-08", 75e6, 4000),
              (2, "A Grinch Story", "2018-12-01", 0, 1),
              (3, "Something Unrelated", "2018-05-01", 75e6, 4000))
    out = suggest_candidates(num, tm, pd.DataFrame(columns=["tmdb_id", "numbers_key"]), n_films=1)
    assert out["numbers_key"].unique().tolist() == ["dr seuss the grinch|2018-11-09"]  # biggest budget
    assert out.iloc[0][["rank", "tmdb_id", "budget_check"]].tolist() == [1, 1, "agree"]
    assert 3 not in out["tmdb_id"].tolist()     # matching budget alone is not enough
    assert out.iloc[0]["imdb_url"] == "https://www.imdb.com/title/tt0000001/"


def test_suggestions_say_which_film_already_holds_a_candidate():
    num = numbers(("Ocean’s 8", "2018-06-08", 70e6))
    tm = tmdb((1, "Ocean's Eight", "2018-06-07", 70e6, 9000))
    matches = pd.DataFrame({"tmdb_id": [1], "numbers_key": ["oceans eight|2018-06-08"]})
    out = suggest_candidates(num, tm, matches)
    assert out.iloc[0]["already_matched_to"] == "oceans eight|2018-06-08"


def test_film_with_no_candidate_still_gets_a_row():
    num = numbers(("Zhuo yao ji", "2015-07-16", 56e6))
    tm = tmdb((1, "Completely Different", "2015-01-01", 1e6))
    out = suggest_candidates(num, tm, pd.DataFrame(columns=["tmdb_id", "numbers_key"]))
    assert len(out) == 1 and pd.isna(out.iloc[0]["rank"])
