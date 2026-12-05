"""Tests for the hand-check decisions and the audit sample in src/match_films.py.

Everything runs on small in-memory tables: no raw files needed.
"""

import pandas as pd
import pytest

from src.match_films import (
    AUDIT_STRATA,
    apply_decisions,
    audit_sample,
    candidates,
    load_decisions,
    match_table,
    one_to_one,
    prepare_numbers,
    prepare_tmdb,
    score,
)


def numbers():
    """The Numbers, in the shape clean.load_numbers returns."""
    return prepare_numbers(pd.DataFrame({
        "title": ["Heat", "Unforgettable", "Obscure"],
        "release_date": pd.to_datetime(["1995-12-15", "2016-02-26", "2010-01-01"]),
        "release_year": pd.array([1995, 2016, 2010], dtype="Int64"),
        "tn_budget": [60e6, 12e6, 1e6],
        "tn_domestic_gross": [67e6, 11e6, 0.5e6],
        "tn_worldwide_gross": [187e6, 17e6, 0.9e6],
    }))


def tmdb():
    return prepare_tmdb(pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "imdb_id": ["tt0113277", "tt0000002", "tt0000003", "tt0000004", "tt0000005"],
        "title": ["Heat", "Unforgettable", "Unforgettable", "Obscure", "Something Else"],
        "original_title": ["Heat", "Unforgettable", "Unforgettable", "Obscure", "Something Else"],
        "release_date": ["1995-12-15", "2016-03-01", "2016-09-01", "2010-01-01", "2010-06-01"],
        "budget": [60e6, 0, 0, 1e6, 0],
        "revenue": [187e6, 0, 0, 0, 0],
        "vote_count": [9000, 10, 10, 3, 1],
    }))


def rule_matches(num, tm):
    return match_table(one_to_one(score(candidates(num, tm), num, tm)))


def decide(*rows):
    """A decisions table as load_decisions would return it."""
    d = pd.DataFrame(rows, columns=["numbers_title", "numbers_release_date", "tmdb_id", "decision"])
    d["note"] = ""
    d["row"] = range(2, len(d) + 2)
    d["tmdb_id"] = pd.array(d["tmdb_id"], dtype="Int64")
    d["numbers_key"] = d["numbers_title"].str.lower() + "|" + d["numbers_release_date"]
    return d


@pytest.fixture
def setup():
    num, tm = numbers(), tmdb()
    return num, tm, rule_matches(num, tm)


def row(m, key):
    hit = m[m["numbers_key"] == key]
    return hit.iloc[0] if len(hit) else None


def test_rules_before_any_decision(setup):
    _, _, m = setup
    assert (m["decided_by"] == "rules").all()
    assert row(m, "heat|1995-12-15")["band"] == "auto"
    unf = row(m, "unforgettable|2016-02-26")
    assert unf["band"] == "review"                       # two TMDB films tie
    assert unf["tmdb_id"] == 2                           # tie goes to the lower id


def test_no_decisions_changes_nothing(setup):
    num, tm, m = setup
    assert apply_decisions(m, decide(), num, tm).equals(m)


def test_accept_moves_a_review_match_to_auto(setup):
    num, tm, m = setup
    out = apply_decisions(m, decide(("Unforgettable", "2016-02-26", 2, "accept")), num, tm)
    unf = row(out, "unforgettable|2016-02-26")
    assert (unf["band"], unf["decided_by"], unf["review_reason"]) == ("auto", "hand", "")
    assert len(out) == len(m)


def test_reject_removes_the_match(setup):
    num, tm, m = setup
    out = apply_decisions(m, decide(("Heat", "1995-12-15", 1, "reject")), num, tm)
    assert row(out, "heat|1995-12-15") is None
    assert len(out) == len(m) - 1


def test_use_forces_a_tmdb_id(setup):
    num, tm, m = setup
    out = apply_decisions(m, decide(("Unforgettable", "2016-02-26", 3, "use")), num, tm)
    unf = row(out, "unforgettable|2016-02-26")
    assert unf["tmdb_id"] == 3
    assert (unf["band"], unf["decided_by"], unf["match_type"]) == ("auto", "hand", "hand")
    assert unf["title_tmdb"] == "Unforgettable" and unf["year_tmdb"] == 2016
    assert out["numbers_key"].is_unique and out["tmdb_id"].is_unique


def test_use_frees_the_film_that_held_the_tmdb_id(setup):
    num, tm, m = setup
    out = apply_decisions(m, decide(("Obscure", "2010-01-01", 1, "use")), num, tm)
    assert row(out, "obscure|2010-01-01")["tmdb_id"] == 1
    assert row(out, "heat|1995-12-15") is None          # Heat lost tmdb_id 1: now unmatched
    assert out["tmdb_id"].is_unique


@pytest.mark.parametrize(
    ("decision_row", "message"),
    [
        (("Heat", "1995-12-15", 1, "maybe"), "line 2.*'maybe' is not one of"),
        (("Heat", "1995-12-16", 1, "accept"), "line 2.*no film in The Numbers"),
        (("Heat", "1995-12-15", 999, "use"), "line 2.*tmdb_id 999 is not"),
    ],
)
def test_bad_decision_rows_fail_naming_the_row(setup, decision_row, message):
    num, tm, m = setup
    with pytest.raises(ValueError, match=message):
        apply_decisions(m, decide(decision_row), num, tm)


def test_a_tmdb_id_used_twice_fails(setup):
    num, tm, m = setup
    d = decide(("Heat", "1995-12-15", 4, "use"), ("Obscure", "2010-01-01", 4, "accept"))
    with pytest.raises(ValueError, match=r"lines \[2, 3\]: tmdb_id 4 is used twice"):
        apply_decisions(m, d, num, tm)


def test_a_film_decided_twice_fails(setup):
    num, tm, m = setup
    d = decide(("Heat", "1995-12-15", 1, "accept"), ("Heat", "1995-12-15", 5, "use"))
    with pytest.raises(ValueError, match="numbers_key heat|1995-12-15 is used twice"):
        apply_decisions(m, d, num, tm)


def test_accepting_a_match_the_rules_did_not_make_fails(setup):
    num, tm, m = setup
    d = decide(("Unforgettable", "2016-02-26", 3, "accept"))  # rules picked 2, not 3
    with pytest.raises(ValueError, match="line 2.*cannot accept tmdb_id 3: the film is matched to 2"):
        apply_decisions(m, d, num, tm)


def test_load_decisions_reads_the_file(tmp_path):
    path = tmp_path / "match_decisions.csv"
    path.write_text("numbers_title,numbers_release_date,tmdb_id,decision,note\n"
                    "The Lion King,2019-07-19,420818, Accept ,remake not original\n"
                    "Heat,1995-12-15,abc,use,\n", encoding="utf-8")
    d = load_decisions(path)
    assert d["numbers_key"].tolist() == ["lion king|2019-07-19", "heat|1995-12-15"]
    assert d["decision"].tolist() == ["accept", "use"]
    assert d.loc[0, "tmdb_id"] == 420818 and pd.isna(d.loc[1, "tmdb_id"])
    assert d["row"].tolist() == [2, 3]


def test_missing_decisions_file_means_no_decisions(tmp_path):
    assert load_decisions(tmp_path / "nope.csv").empty


def fake_matches():
    rows = []
    for match_type, n in [("exact", 30), ("year_pm1", 10), ("fuzzy", 10), ("hand", 5)]:
        for i in range(n):
            rows.append({"numbers_key": f"{match_type}{i}|2010-01-01", "tmdb_id": len(rows),
                         "imdb_id": f"tt{len(rows):07d}", "match_type": match_type,
                         "title_num": "x", "year_num": 2010, "title_tmdb": "x", "year_tmdb": 2010,
                         "budget_num": 1.0, "budget_tmdb": 1.0, "score": 100.0,
                         "band": "auto" if i % 5 else "review",
                         "decided_by": "hand" if match_type == "hand" else "rules"})
    return pd.DataFrame(rows)


def test_audit_sample_is_stratified_and_reproducible():
    m = fake_matches()
    a = audit_sample(m)
    assert a["match_type"].value_counts().to_dict() == AUDIT_STRATA
    assert len(a) == 20
    assert set(a["tmdb_id"]) <= set(m.loc[(m.band == "auto") & (m.decided_by == "rules"), "tmdb_id"])
    assert a["imdb_url"].str.fullmatch(r"https://www\.imdb\.com/title/tt\d{7}/").all()
    assert (a["verdict"] == "").all() and (a["note"] == "").all()
    assert a.equals(audit_sample(m))                     # seed 42: same sample every time
