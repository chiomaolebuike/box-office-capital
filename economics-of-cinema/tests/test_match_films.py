"""Tests for the matching rules in src/match_films.py, on small in-memory tables."""

import pandas as pd
import pytest

from src.clean import normalise
from src.match_films import (
    candidates,
    main,
    match_summary,
    match_table,
    one_to_one,
    prepare_numbers,
    prepare_tmdb,
    review_reasons,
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


def matched(num, tm):
    """All rule-based matches as matches.csv has them, keyed by The Numbers title + year."""
    first, gap = run(num, tm)
    m = match_table(pd.concat([first, gap], ignore_index=True))
    return {(r.title_num, r.year_num): r for r in m.itertuples(index=False)}


# ---- title cleaning --------------------------------------------------------

@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Bridget Jones’s Baby", "bridget joness baby"),       # curly apostrophe
        ("Bridget Jones's Baby", "bridget joness baby"),       # straight apostrophe
        ("Rocky II", "rocky 2"),
        ("Fast & Furious", "fast and furious"),
        ("The Lion King", "lion king"),
        ("Mission: Impossible—Fallout", "mission impossible fallout"),
        ("Mission: Impossible - Fallout", "mission impossible fallout"),
        ("Birds of Prey (And the Fantabulous Emancipation…", "birds of prey and the fantabulous emancipation"),
    ],
)
def test_normalise(title, expected):
    assert normalise(title) == expected


# ---- the four rule-based passes ------------------------------------------------

def test_remakes_stay_separate():
    num = numbers(("The Lion King", "1994-06-15", 45e6), ("The Lion King", "2019-07-19", 260e6),
                  ("Dune", "1984-12-14", 40e6), ("Dune", "2021-10-22", 165e6))
    tm = tmdb((8587, "The Lion King", "1994-06-15", 45e6), (420818, "The Lion King", "2019-07-12", 260e6),
              (841, "Dune", "1984-12-14", 40e6), (438631, "Dune", "2021-09-15", 165e6))
    m = matched(num, tm)
    assert m[("The Lion King", 1994)].tmdb_id == 8587
    assert m[("The Lion King", 2019)].tmdb_id == 420818
    assert m[("Dune", 1984)].tmdb_id == 841
    assert m[("Dune", 2021)].tmdb_id == 438631
    assert all(r.match_type == "exact" and r.band == "auto" for r in m.values())


def test_curly_and_straight_apostrophes_match():
    num = numbers(("Bridget Jones’s Baby", "2016-09-16", 35e6))
    tm = tmdb((95610, "Bridget Jones's Baby", "2016-09-14", 35e6))
    r = matched(num, tm)[("Bridget Jones’s Baby", 2016)]
    assert (r.tmdb_id, r.match_type, r.band) == (95610, "exact", "auto")


def test_truncated_title_matches_the_full_title():
    num = numbers(("Birds of Prey (And the Fantabulous Emancipation…", "2020-02-07", 84.5e6))
    tm = tmdb((495764, "Birds of Prey (and the Fantabulous Emancipation of One Harley Quinn)",
               "2020-02-05", 84.5e6))
    r = matched(num, tm)[("Birds of Prey (And the Fantabulous Emancipation…", 2020)]
    assert (r.tmdb_id, r.band) == (495764, "auto")


@pytest.mark.parametrize(
    ("numbers_title", "tmdb_title"),
    [("Zoolander II", "Zoolander 2"), ("Fast & Furious", "Fast and Furious"),
     ("The Grudge", "Grudge"), ("Mission: Impossible—Fallout", "Mission: Impossible - Fallout")],
)
def test_title_variants_match_exactly(numbers_title, tmdb_title):
    num = numbers((numbers_title, "2010-05-01", 10e6))
    tm = tmdb((1, tmdb_title, "2010-05-01", 10e6))
    r = matched(num, tm)[(numbers_title, 2010)]
    assert (r.tmdb_id, r.match_type, r.band) == (1, "exact", "auto")


def test_one_to_one_uses_each_film_once_on_each_side():
    num = numbers(("Unforgettable", "2016-02-26", 12e6), ("Unforgettable", "2016-04-21", 12e6),
                  ("Unforgettable", "2017-04-21", 12e6), ("Home", "2009-06-05", 12e6),
                  ("Home", "2015-03-27", 135e6))
    tm = tmdb((1, "Unforgettable", "2016-03-01", 12e6), (2, "Unforgettable", "2016-09-01", 0),
              (3, "Unforgettable", "2017-04-20", 12e6), (4, "Home", "2009-06-05", 0),
              (5, "Home", "2015-03-26", 135e6), (6, "Home", "2009-01-01", 0))
    first, gap = run(num, tm)
    m = match_table(pd.concat([first, gap], ignore_index=True))
    assert m["numbers_key"].is_unique
    assert m["tmdb_id"].is_unique
    assert len(m) == 5                           # every film still found a partner


def test_one_year_apart_with_no_budget_to_confirm_goes_to_review():
    num = numbers(("Cavite", "2006-05-26", 7_000))
    tm = tmdb((1, "Cavite", "2005-03-01", 0))
    r = matched(num, tm)[("Cavite", 2006)]
    assert (r.match_type, r.band, r.review_reason) == ("year_pm1", "review", "no TMDB budget to confirm")


def test_one_year_apart_with_agreeing_budget_is_auto():
    num = numbers(("Joyeux Noël", "2006-03-03", 22e6))
    tm = tmdb((1, "Joyeux Noel", "2005-11-09", 22e6))
    r = matched(num, tm)[("Joyeux Noël", 2006)]
    assert (r.match_type, r.band) == ("year_pm1", "auto")


# ---- the command line: --min-match-rate ---------------------------------------

@pytest.fixture
def raw_files(tmp_path):
    """Two films in The Numbers (its real header), one of which TMDB has: a 50% match rate."""
    numbers_csv, tmdb_csv = tmp_path / "numbers.csv", tmp_path / "tmdb.csv"
    pd.DataFrame({"ReleaseDate": ["2019-07-19", "2015-01-01"],
                  "Movie": ["The Lion King", "Nowhere To Be Found"],
                  "ProductionBudget": [260e6, 1e6], "DomesticGross": [543e6, 1e5],
                  "WorldwideGross": [1657e6, 2e5]}).to_csv(numbers_csv, index=False)
    pd.DataFrame({"id": [420818], "imdb_id": ["tt6105098"], "title": ["The Lion King"],
                  "original_title": ["The Lion King"], "release_date": ["2019-07-12"],
                  "budget": [260e6], "revenue": [1657e6], "status": ["Released"],
                  "vote_count": [9000]}).to_csv(tmdb_csv, index=False)
    out = tmp_path / "out"
    return ["--numbers", str(numbers_csv), "--tmdb", str(tmdb_csv), "--out", str(out),
            "--decisions", str(tmp_path / "no_decisions.csv")], out


def test_min_match_rate_fails_the_run_when_too_few_films_match(raw_files):
    args, out = raw_files
    with pytest.raises(SystemExit, match="Match rate 50.0% is below the minimum 90%"):
        main([*args, "--min-match-rate", "0.9"])
    assert "below the minimum" in (out / "match_report.md").read_text(encoding="utf-8")


def test_min_match_rate_passes_when_enough_films_match(raw_files):
    args, out = raw_files
    main([*args, "--min-match-rate", "0.5"])     # exactly at the minimum passes
    matches = pd.read_csv(out / "matches.csv")
    assert matches["numbers_key"].tolist() == ["lion king|2019-07-19"]
    assert "passed" in (out / "match_report.md").read_text(encoding="utf-8")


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


# ---- summaries used by notebooks/00_data_cleaning.ipynb ---------------------

def test_match_summary_and_review_reasons():
    matches = pd.DataFrame({
        "band": ["auto", "auto", "review", "review", "review"],
        "review_reason": ["", "", "budgets disagree", "no TMDB budget to confirm", "budgets disagree"],
        "decided_by": ["rules", "hand", "rules", "rules", "rules"],
    })
    numbers = pd.DataFrame({"release_date": pd.to_datetime(
        ["2000-01-01"] * 8 + [None, None])})                      # 8 dated films, 2 undated
    s = match_summary(matches, numbers)
    assert s[["films", "matched", "auto", "review", "unmatched", "decided_by_hand"]].tolist() == [
        8, 5, 2, 3, 3, 1]
    assert s["match_rate"] == 5 / 8
    assert review_reasons(matches).to_dict() == {"budgets disagree": 2, "no TMDB budget to confirm": 1}
