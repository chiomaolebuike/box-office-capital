"""Tests for src/franchise.py: the three rules, the hand corrections and the audit sample.

Everything runs on small in-memory tables: no raw files needed.
"""

import pandas as pd
import pytest

from src.franchise import (
    AUDIT_STRATA,
    audit_sample,
    check_decisions,
    earlier_films,
    flag_films,
    franchise_keyword,
    has_title_number,
    keyword_list,
    load_decisions,
    title_stem,
)


def films(rows: list[tuple]) -> pd.DataFrame:
    """films_clean plus keywords: (tmdb_id, title, release_date, keywords)."""
    return pd.DataFrame([{"tmdb_id": i, "title": t, "release_date": d, "keywords": k,
                          "release_year": int(d[:4]), "budget": 150e6}
                         for i, t, d, k in rows])


def catalogue(rows: list[tuple]) -> pd.DataFrame:
    """The raw TMDB file: (id, title, release_date, vote_count)."""
    return pd.DataFrame(rows, columns=["id", "title", "release_date", "vote_count"])


# ---------- one film at a time ----------

def test_keyword_list_splits_and_lowercases():
    assert keyword_list("Sequel, Superhero , based on comic") == ["sequel", "superhero", "based on comic"]
    assert keyword_list(None) == [] and keyword_list("  ") == []


@pytest.mark.parametrize("keywords, expected", [
    ("superhero, sequel", "sequel"),
    ("live action remake", "live action remake"),
    ("marvel cinematic universe (mcu), hero", "marvel cinematic universe (mcu)"),
    ("parallel universe, time travel", None),         # a plot device, not a film universe
    ("franchise, fast food", None),                   # a business franchise (The Founder)
    ("based on comic", None),                         # an adaptation: the first film is original
    (None, None),
])
def test_franchise_keyword(keywords, expected):
    assert franchise_keyword(keywords) == expected


@pytest.mark.parametrize("title, expected", [
    ("Iron Man 2", True), ("Rocky IV", True), ("The Hangover Part II", True),
    ("Insidious: Chapter 2", True), ("Kill Bill: Vol. 2", True), ("Che: Part Two", True),
    ("Saw 3D", False), ("Apollo 13", False), ("Ocean's Eleven", False), ("Seven", False),
    ("1917", False), (None, False),
])
def test_has_title_number(title, expected):
    assert has_title_number(title) is expected


@pytest.mark.parametrize("title, expected", [
    ("X-Men: Apocalypse", "x-men"),
    ("Terminator 3: Rise of the Machines", "terminator"),     # "The" dropped on both sides
    ("The Hobbit: An Unexpected Journey", "hobbit"),
    ("Mad Max: Fury Road", "mad max"),
    ("Up", None),                                             # no colon or number
    ("It: Chapter Two", None),                                # stem too short to match on
    (": odd", None),
])
def test_title_stem(title, expected):
    assert title_stem(title) == expected


# ---------- whole tables ----------

def test_earlier_films_needs_a_popular_film_released_well_before():
    f = films([(1, "X-Men: Apocalypse", "2016-05-18", ""),
               (2, "Obscure: The Return", "2010-01-01", ""),       # namesake has few votes
               (3, "Twin: Part One", "2010-01-01", ""),            # namesake released after
               (4, "Plain Title", "2010-01-01", "")])
    c = catalogue([(10, "X-Men", "2000-07-13", 5000), (11, "Obscure", "2005-01-01", 3),
                   (12, "Twin", "2012-01-01", 500), (13, "X-Men", "1990-01-01", 60)])
    out = earlier_films(f, c)
    assert out.iloc[0] == "X-Men (1990)"                  # the first one
    assert out.iloc[1:].isna().all()


def test_flag_films_records_the_rule_that_fired_in_priority_order():
    f = films([(1, "Iron Man 2", "2010-05-07", "sequel"),     # keyword and number: keyword wins
               (2, "Taxi 4", "2007-02-14", ""),
               (3, "Blade: Trinity", "2004-12-08", ""),
               (4, "Heat", "1995-12-15", "heist")])
    c = catalogue([(30, "Blade", "1998-08-21", 3000)])
    out = flag_films(f, c).set_index("tmdb_id")
    assert list(out["rule"]) == ["keyword", "title_number", "earlier_film", "none"]
    assert list(out["is_franchise"]) == [True, True, True, False]
    assert out.loc[1, "reason"] == "keyword: sequel"
    assert out.loc[3, "reason"] == "earlier_film: Blade (1998)"
    assert out.loc[4, "reason"] == "none"


def test_hand_decisions_override_the_rules_both_ways():
    f = films([(1, "District 9", "2009-08-14", ""), (2, "Skyfall", "2012-10-26", "")])
    d = pd.DataFrame({"tmdb_id": [1, 2], "title": ["District 9", "Skyfall"],
                      "decision": ["original", "franchise"],
                      "note": ["standalone; the 9 is part of the name", "James Bond sequel"]})
    out = flag_films(f, catalogue([]), d).set_index("tmdb_id")
    assert list(out["is_franchise"]) == [False, True]
    assert list(out["rule"]) == ["title_number", "none"]         # what the rules said is kept
    assert out.loc[2, "reason"] == "hand: James Bond sequel"


def test_bad_decisions_are_refused_with_the_line():
    f = films([(1, "Heat", "1995-12-15", "")])
    d = pd.DataFrame({"tmdb_id": [1, 1, 99], "title": ["Heat", "Heat", "Ghost"],
                      "decision": ["sequel", "original", "original"], "note": ["", "", ""]})
    with pytest.raises(ValueError) as err:
        check_decisions(d, f)
    message = str(err.value)
    assert "line 2 (Heat): decision 'sequel'" in message
    assert "tmdb_id 99 is not in films_clean" in message
    assert "tmdb_id 1 has more than one decision" in message


def test_load_decisions_reads_the_file_and_tolerates_none(tmp_path):
    assert load_decisions(tmp_path / "missing.csv").empty
    path = tmp_path / "d.csv"
    path.write_text("tmdb_id,title,decision,note\n7,Heat, Original ,x\n", encoding="utf-8")
    assert load_decisions(path)["decision"].tolist() == ["original"]
    path.write_text("tmdb_id,decision\n7,original\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        load_decisions(path)


def test_audit_sample_takes_each_stratum_and_only_big_unflagged_films():
    rows = []
    for rule, n in AUDIT_STRATA.items():
        for k in range(n + 2):
            rows.append({"tmdb_id": len(rows), "title": f"{rule} {k}", "release_year": 2010,
                         "rule": rule, "reason": rule, "is_franchise": rule != "none"})
    flags = pd.DataFrame(rows)
    budgets = flags[["tmdb_id"]].assign(budget=150e6)
    budgets.loc[flags["rule"] == "none", "budget"] = [5e6, 5e6] + [150e6] * AUDIT_STRATA["none"]
    sample = audit_sample(flags, budgets)
    assert len(sample) == sum(AUDIT_STRATA.values()) == 30
    assert sample["rule"].value_counts().to_dict() == AUDIT_STRATA
    assert (sample.loc[sample["rule"] == "none", "budget"] >= 100e6).all()
    assert {"verdict", "note"} <= set(sample.columns)
    assert sample.equals(audit_sample(flags, budgets))          # same seed, same films


def test_audit_sample_says_when_a_stratum_is_too_small():
    flags = pd.DataFrame({"tmdb_id": [1], "title": ["A"], "release_year": [2010], "rule": ["keyword"],
                          "reason": ["keyword: sequel"], "is_franchise": [True]})
    with pytest.raises(ValueError, match="keyword"):
        audit_sample(flags, flags[["tmdb_id"]].assign(budget=1e8))
