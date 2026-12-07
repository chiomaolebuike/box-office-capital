"""
match_films.py: link The Numbers (money) to TMDB (film attributes) automatically.

Pipeline
  1. Normalise titles on both sides (case, accents, "&", leading "The", II -> 2, punctuation).
  2. Find candidates in four passes, each blocked by release year so it stays fast on 1M rows:
       exact      same normalised title, same year
       year_pm1   same normalised title, release years 1 apart (festival vs. wide release)
       truncated  The Numbers cut a long title short with "…": match on its start
       fuzzy      title similarity >= FUZZY_MIN, same year or 1 apart (films with no exact hit)
  3. Score every candidate (title similarity, year gap, budget agreement, TMDB vote count).
  4. Enforce one-to-one: best-scoring pairs win; each film is used once on each side.
  5. Sort each match into a band:
       auto    exact title + same year with no close rival, or a looser match whose
               budget agrees with The Numbers
       review  everything else: the only rows a person needs to check
  5b. Recover films still unmatched with one more pass, against TMDB films still free:
       year_gap   same normalised title, release years 2-3 apart (long festival runs,
                  late US releases). auto only if the budgets agree within +-50% and
                  it is the film's only such candidate; otherwise review.
  6. Apply the hand-check decisions in data/manual/match_decisions.csv, last:
       accept  a review match becomes auto
       reject  the match is removed; the film becomes unmatched
       use     the film is matched to the given tmdb_id instead (whichever film held
               that tmdb_id loses it)
     `decided_by` says whether the rules or a person decided each match.
  7. Write matches, unmatched films and a short report; on the first run, also a
     stratified sample of automatic matches to hand-check (match_audit.csv, #13).

Every film from The Numbers gets a stable `numbers_key`: its normalised title plus
release date ("lion king|2019-07-19"). It is written to every output file and is how
other code (src/clean.py, data/manual/match_decisions.csv) refers to a film. `num_id`,
the film's row number in the raw file, is kept only as a convenience column.

Usage (from economics-of-cinema/)
  python src/match_films.py \
      --numbers data/raw/the_numbers_movie_budgets_2022.csv \
      --tmdb    data/raw/TMDB_movie_dataset_v11.csv \
      --out     data/processed

Needs: pandas, rapidfuzz  (pip install -r requirements.txt)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

if __package__ in (None, ""):  # run as a script: make `src.` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# One loader and one title normaliser for The Numbers, shared with clean.py
from src.clean import load_numbers, normalise, numbers_key  # noqa: E402

TMDB_COLS = ["id", "imdb_id", "title", "original_title", "release_date",
             "budget", "revenue", "status", "vote_count"]

FUZZY_MIN = 88          # minimum title similarity (0-100) for a fuzzy candidate
AUTO_SCORE = 92         # final score needed for the "auto" band
BUDGET_TOLERANCE = 0.5  # budgets within +-50% count as agreeing
YEAR_GAP = (2, 3)       # release-year gaps tried by the year_gap pass


def prepare_numbers(numbers: pd.DataFrame) -> pd.DataFrame:
    """Turn the output of clean.load_numbers into the matcher's table: one row per dated film.

    `num_id` is the row number in the raw file. Films with no release date are dropped:
    without a year there is nothing to block candidates on.
    """
    num = numbers.rename(columns={"release_date": "date", "release_year": "year",
                                  "tn_budget": "budget", "tn_domestic_gross": "domestic",
                                  "tn_worldwide_gross": "worldwide"})
    num = num.assign(num_id=np.arange(len(num))).dropna(subset=["date"]).copy()
    num["year"] = num["year"].astype(int)
    num["norm"] = num["title"].map(normalise)
    num["numbers_key"] = numbers_key(num["title"], num["date"])
    if num["numbers_key"].duplicated().any():
        dupes = num.loc[num["numbers_key"].duplicated(keep=False), "numbers_key"].unique()
        raise ValueError(f"numbers_key is not unique for: {list(dupes)[:10]}")
    return num.reset_index(drop=True)


def prepare_tmdb(tm: pd.DataFrame) -> pd.DataFrame:
    """Add the release year and normalised titles to a TMDB table."""
    tm = tm.copy()
    if "year" not in tm:
        tm["year"] = pd.to_datetime(tm["release_date"], errors="coerce").dt.year
    tm["norm"] = tm["title"].map(normalise)
    tm["norm_orig"] = tm["original_title"].map(normalise) if "original_title" in tm else ""
    tm["vote_count"] = tm["vote_count"] if "vote_count" in tm else 0
    return tm


def load(numbers_path: str, tmdb_path: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Read both sources. Returns (numbers, tmdb, films skipped for having no release date)."""
    raw = load_numbers(Path(numbers_path))
    num = prepare_numbers(raw)

    # TMDB is ~1M rows / 680 MB: read it in chunks and keep only plausible candidates,
    # so this runs on a laptop with little free memory.
    lo, hi = num["year"].min() - max(YEAR_GAP), num["year"].max() + max(YEAR_GAP)
    parts = []
    for ch in pd.read_csv(tmdb_path, usecols=lambda c: c in TMDB_COLS, chunksize=100_000,
                          dtype={"imdb_id": "string"}, low_memory=False):
        ch = ch[ch.get("status", "Released").fillna("Released") == "Released"]
        ch = ch.assign(year=pd.to_datetime(ch["release_date"], errors="coerce").dt.year)
        ch = ch[ch["year"].between(lo, hi)]
        # A film in The Numbers was released in cinemas, so its TMDB entry has at least
        # one vote or a money figure. This drops most of TMDB's long tail of stubs.
        known = (ch.get("vote_count", 0) > 0) | (ch.get("budget", 0) > 0) | (ch.get("revenue", 0) > 0)
        parts.append(ch[known].drop(columns=["status"], errors="ignore"))
    tm = prepare_tmdb(pd.concat(parts, ignore_index=True))
    return num, tm, len(raw) - len(num)


def title_keys(tm: pd.DataFrame) -> pd.DataFrame:
    """(id, year, norm) for every TMDB film, once under its title and once under its original title."""
    keys = pd.concat([tm[["id", "year", "norm"]],
                      tm[["id", "year", "norm_orig"]].rename(columns={"norm_orig": "norm"})])
    return keys[keys["norm"] != ""].drop_duplicates()


def candidates(num: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    out = []
    # passes 1-2: exact normalised title (title or original_title), year gap 0 or 1
    keys = title_keys(tm)
    for gap in (0, 1, -1):
        shifted = num[["num_id", "year", "norm"]].assign(year=num["year"] + gap)
        hit = shifted.merge(keys, on=["norm", "year"])[["num_id", "id"]]
        hit["title_score"] = 100.0
        out.append(hit)

    # pass 3: The Numbers cuts long titles short with "…": match on the start of the title
    trunc = num[num["title"].str.contains(r"(?:\u2026|\.\.\.)\s*$", na=False, regex=True)]
    by_year_t = {y: g for y, g in tm[["id", "year", "norm"]].groupby("year")}
    rows = []
    for nid, year, norm in trunc[["num_id", "year", "norm"]].itertuples(index=False):
        for y in (year - 1, year, year + 1):
            g = by_year_t.get(y)
            if g is not None and len(norm) >= 12:
                for tid in g.loc[g["norm"].str.startswith(norm), "id"]:
                    rows.append((nid, tid, 99.0))
    out.append(pd.DataFrame(rows, columns=["num_id", "id", "title_score"]))

    # pass 4: fuzzy, only for films with no exact-title candidate, within the same or
    # neighbouring year. Pools are built once per year, so this stays fast.
    exact_ids = set().union(*(o["num_id"] for o in out))
    by_year = {y: (g["norm"].tolist(), g["id"].to_numpy()) for y, g in tm.groupby("year")}
    pools: dict = {}
    rows = []
    for nid, year, norm in num.loc[~num["num_id"].isin(exact_ids), ["num_id", "year", "norm"]].itertuples(index=False):
        if not norm:
            continue
        if year not in pools:
            names, ids = [], []
            for y in (year - 1, year, year + 1):
                if y in by_year:
                    names += by_year[y][0]
                    ids += list(by_year[y][1])
            pools[year] = (names, ids)
        names, ids = pools[year]
        for _, score, idx in process.extract(norm, names, scorer=fuzz.token_sort_ratio,
                                             score_cutoff=FUZZY_MIN, limit=3):
            rows.append((nid, ids[idx], float(score)))
    out.append(pd.DataFrame(rows, columns=["num_id", "id", "title_score"]))
    cand = pd.concat([o for o in out if len(o)] or out, ignore_index=True)  # skip empty passes
    return cand.sort_values("title_score", ascending=False).drop_duplicates(["num_id", "id"])


def score(cand: pd.DataFrame, num: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    c = (cand.merge(num.add_suffix("_num"), left_on="num_id", right_on="num_id_num")
             .merge(tm.add_suffix("_tmdb"), left_on="id", right_on="id_tmdb"))
    c["year_diff"] = (c["year_num"] - c["year_tmdb"]).abs()
    tb = c["budget_tmdb"].where(c["budget_tmdb"] > 0)
    c["budget_ratio"] = tb / c["budget_num"]
    agree = (c["budget_ratio"] - 1).abs() <= BUDGET_TOLERANCE
    c["budget_check"] = np.select([tb.isna(), agree], ["no_tmdb_budget", "agree"], "disagree")

    s = c["title_score"] - 6 * c["year_diff"]
    s += np.select([c["budget_check"] == "agree", c["budget_check"] == "disagree"], [5, -15], 0)
    s += np.log1p(c["vote_count_tmdb"].fillna(0)) * 0.3      # prefer the well-known film on ties
    c["score"] = s.round(1)
    exact_title = c["title_score"] == 100
    c["match_type"] = np.select(
        [exact_title & (c["year_diff"] == 0), exact_title & (c["year_diff"] == 1), exact_title],
        ["exact", "year_pm1", "year_gap"], "fuzzy")
    return c


def pick_pairs(c: pd.DataFrame) -> pd.DataFrame:
    """Greedy one-to-one: best-scoring pairs win; each film is used once on each side.

    Adds runner_up_gap: how far the pick is ahead of the film's next-best candidate.
    """
    # Stable order: best score first; exact ties go to the lower num_id / tmdb_id, so a
    # rerun on the same data always picks the same pairs.
    c = c.sort_values(["score", "num_id", "id"], ascending=[False, True, True], kind="mergesort")
    used_num, used_tmdb, keep = set(), set(), []
    for i, r in zip(c.index, c[["num_id", "id"]].itertuples(index=False)):
        if r.num_id in used_num or r.id in used_tmdb:
            continue
        used_num.add(r.num_id)
        used_tmdb.add(r.id)
        keep.append(i)
    m = c.loc[keep].copy()
    second = c.groupby("num_id")["score"].apply(lambda s: s.iloc[1] if len(s) > 1 else np.nan)
    m["runner_up_gap"] = (m["score"] - m["num_id"].map(second)).round(1)
    return m


def one_to_one(c: pd.DataFrame) -> pd.DataFrame:
    m = pick_pairs(c)
    # runner-up gap: a close second candidate means the pick is ambiguous
    unique = ~(m["runner_up_gap"] < 5)            # no close second candidate
    exact = m["match_type"] == "exact"
    # Exact title + same year: trust it even if TMDB's budget differs (TMDB budgets are noisy;
    # The Numbers is the source of truth for money). Anything looser needs the budget to agree.
    auto = unique & (exact | ((m["score"] >= AUTO_SCORE) & (m["budget_check"] == "agree")))
    m["band"] = np.where(auto, "auto", "review")
    m["review_reason"] = np.select(
        [auto, ~unique, m["budget_check"] == "disagree", m["budget_check"] == "no_tmdb_budget"],
        ["", "close second candidate", "budgets disagree", "no TMDB budget to confirm"],
        "low score")
    return m


def year_gap_matches(m: pd.DataFrame, num: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Pass 5: exact title, release years 2-3 apart, for films the first passes left unmatched.

    Only TMDB films not already matched are used, so earlier matches never change.
    auto needs both: budgets agree within +-50%, and no other TMDB film with that title
    2-3 years away (matched or not). Everything else goes to review.
    """
    left = num[~num["num_id"].isin(m["num_id"])]
    keys = title_keys(tm)
    gaps = [g for gap in YEAR_GAP for g in (gap, -gap)]
    hits = [left[["num_id", "year", "norm"]].assign(year=left["year"] + g)
            .merge(keys, on=["norm", "year"])[["num_id", "id"]] for g in gaps]
    cand = pd.concat(hits, ignore_index=True).drop_duplicates()
    if cand.empty:
        return m.iloc[:0]
    cand["n_candidates"] = cand.groupby("num_id")["id"].transform("nunique")
    cand = cand[~cand["id"].isin(m["id"])].assign(title_score=100.0)
    g = pick_pairs(score(cand, num, tm))
    only_one = g["n_candidates"] == 1
    agree = g["budget_check"] == "agree"
    auto = only_one & agree
    g["band"] = np.where(auto, "auto", "review")
    g["review_reason"] = np.select(
        [auto, ~only_one, g["budget_check"] == "disagree", g["budget_check"] == "no_tmdb_budget"],
        ["", "other candidates 2-3 years apart", "budgets disagree", "no TMDB budget to confirm"],
        "low score")
    return g.drop(columns="n_candidates")


SUGGEST_FILMS, SUGGEST_PER_FILM = 50, 3
SUGGEST_MIN_SIMILARITY = 60   # loose on purpose: a person confirms every suggestion
SUGGEST_YEARS = 3
SUGGEST_COLUMNS = ["numbers_key", "title_num", "year_num", "budget_num", "rank", "tmdb_id",
                   "title_tmdb", "original_title_tmdb", "year_tmdb", "budget_tmdb", "budget_check",
                   "title_similarity", "already_matched_to", "imdb_url"]


def suggest_candidates(left: pd.DataFrame, tm: pd.DataFrame, matches: pd.DataFrame,
                       n_films: int = SUGGEST_FILMS, per_film: int = SUGGEST_PER_FILM) -> pd.DataFrame:
    """For the biggest-budget unmatched films, the TMDB films a person should look at first.

    Title similarity is the mean of two rapidfuzz scores on the title or original title:
    token_set_ratio (so "The Grinch" fits inside "Dr. Seuss' The Grinch") and
    token_sort_ratio (so a short title like "A Mission" cannot win just by being inside
    "Mission: Impossible—Fallout"). Searches +-3 years across all TMDB films, including
    ones already matched (already_matched_to then names the film holding it). Ranked by
    similarity, budget agreement, year gap and TMDB votes. Nothing here is applied:
    confirmed picks go into data/manual/match_decisions.csv as "use" rows.
    """
    films = left.sort_values(["budget", "num_id"], ascending=[False, True]).head(n_films)
    held_by = dict(zip(matches["tmdb_id"], matches["numbers_key"]))
    by_year = {y: g for y, g in tm.groupby("year")}
    rows = []
    for f in films.itertuples(index=False):
        years = [by_year[y] for y in range(f.year - SUGGEST_YEARS, f.year + SUGGEST_YEARS + 1)
                 if y in by_year]
        pool = pd.concat(years) if years else tm.iloc[:0]   # no TMDB film near that year
        sim = np.maximum(*(
            (process.cdist([f.norm], names, scorer=fuzz.token_set_ratio)[0]
             + process.cdist([f.norm], names, scorer=fuzz.token_sort_ratio)[0]) / 2
            for names in (pool["norm"].tolist(), pool["norm_orig"].fillna("").tolist())))
        c = pool.assign(title_similarity=sim)[sim >= SUGGEST_MIN_SIMILARITY]
        tb = c["budget"].where(c["budget"] > 0)
        ratio = tb / f.budget
        c = c.assign(year_diff=(c["year"] - f.year).abs(),
                     budget_check=np.select([tb.isna(), (ratio - 1).abs() <= BUDGET_TOLERANCE],
                                            ["no_tmdb_budget", "agree"], "disagree"))
        rank = (c["title_similarity"] - 5 * c["year_diff"]
                + 15 * (c["budget_check"] == "agree") - 15 * (c["budget_check"] == "disagree")
                + np.log1p(c["vote_count"].fillna(0)))      # a $50M+ film has thousands of votes
        c = c.assign(rank_score=rank).sort_values(["rank_score", "id"], ascending=[False, True])
        base = {"numbers_key": f.numbers_key, "title_num": f.title, "year_num": f.year,
                "budget_num": f.budget}
        if c.empty:
            rows.append({**base, "rank": None})
        for i, t in enumerate(c.head(per_film).itertuples(index=False), start=1):
            rows.append({**base, "rank": i, "tmdb_id": t.id, "title_tmdb": t.title,
                         "original_title_tmdb": t.original_title, "year_tmdb": t.year,
                         "budget_tmdb": t.budget, "budget_check": t.budget_check,
                         "title_similarity": round(t.title_similarity, 1),
                         "already_matched_to": held_by.get(t.id, ""),
                         "imdb_url": f"https://www.imdb.com/title/{t.imdb_id}/"
                         if isinstance(t.imdb_id, str) else ""})
    out = pd.DataFrame(rows).reindex(columns=SUGGEST_COLUMNS)
    return out.astype({"rank": "Int64", "year_tmdb": "Int64", "tmdb_id": "Int64"})


def match_summary(matches: pd.DataFrame, numbers: pd.DataFrame) -> pd.Series:
    """Headline figures for a matches.csv and The Numbers table (from clean.load_numbers)."""
    films = int(numbers["release_date"].notna().sum())     # undated films are never matched
    return pd.Series({
        "films": films,
        "matched": len(matches),
        "match_rate": len(matches) / films if films else float("nan"),
        "auto": int((matches["band"] == "auto").sum()),
        "review": int((matches["band"] == "review").sum()),
        "unmatched": films - len(matches),
        "decided_by_hand": int((matches.get("decided_by") == "hand").sum()),
    }, dtype=object)   # keep counts as whole numbers next to the rate


def review_reasons(matches: pd.DataFrame) -> pd.Series:
    """How many review matches there are for each reason, largest first."""
    return matches.loc[matches["band"] == "review", "review_reason"].value_counts()


MATCH_COLUMNS = {  # column in the scored table -> column in matches.csv
    "numbers_key_num": "numbers_key", "num_id": "num_id", "id": "tmdb_id",
    "imdb_id_tmdb": "imdb_id", "title_num": "title_num", "title_tmdb": "title_tmdb",
    "year_num": "year_num", "year_tmdb": "year_tmdb", "budget_num": "budget_num",
    "budget_tmdb": "budget_tmdb", "domestic_num": "domestic_num",
    "worldwide_num": "worldwide_num", "match_type": "match_type",
    "title_score": "title_score", "year_diff": "year_diff", "budget_check": "budget_check",
    "score": "score", "runner_up_gap": "runner_up_gap", "band": "band",
    "review_reason": "review_reason",
}
UNMATCHED_COLUMNS = ["numbers_key", "num_id", "title", "year", "budget"]

DECISION_COLUMNS = ["numbers_title", "numbers_release_date", "tmdb_id", "decision", "note"]
DECISIONS = {"accept", "reject", "use"}
DECISIONS_FILE = "data/manual/match_decisions.csv"

AUDIT_SEED = 42
AUDIT_STRATA = {"exact": 12, "year_pm1": 4, "fuzzy": 4}  # fuzzy includes truncated titles


def match_table(m: pd.DataFrame) -> pd.DataFrame:
    """The columns written to matches.csv and matches_to_review.csv, in a fixed order."""
    out = m[list(MATCH_COLUMNS)].rename(columns=MATCH_COLUMNS).reset_index(drop=True)
    out = out.astype({"year_num": "Int64", "year_tmdb": "Int64", "year_diff": "Int64"})
    return out.assign(decided_by="rules")


# ---- hand-check decisions --------------------------------------------------------

def load_decisions(path: str | Path) -> pd.DataFrame:
    """Read match_decisions.csv and add each row's numbers_key. A missing file means no decisions."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=[*DECISION_COLUMNS, "numbers_key", "row"])
    d = pd.read_csv(path, dtype={"numbers_title": "string", "decision": "string", "note": "string"})
    missing = [c for c in DECISION_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"{path.name} is missing column(s) {missing}")
    d["row"] = np.arange(len(d)) + 2          # line number in the file (line 1 is the header)
    d["decision"] = d["decision"].fillna("").str.strip().str.lower()
    d["tmdb_id"] = pd.to_numeric(d["tmdb_id"], errors="coerce").astype("Int64")  # "abc" -> empty
    d["numbers_key"] = numbers_key(d["numbers_title"], d["numbers_release_date"])
    return d


def check_decisions(d: pd.DataFrame, num: pd.DataFrame, tm: pd.DataFrame) -> None:
    """Fail, naming the row, on anything that would make a decision ambiguous."""
    errors = []
    for r in d.itertuples(index=False):
        where = f"match_decisions.csv line {r.row} ({r.numbers_title}, {r.numbers_release_date})"
        if r.decision not in DECISIONS:
            errors.append(f"{where}: decision {r.decision!r} is not one of {sorted(DECISIONS)}")
        if pd.isna(r.numbers_key) or r.numbers_key not in set(num["numbers_key"]):
            errors.append(f"{where}: no film in The Numbers has numbers_key {r.numbers_key!r}")
        if pd.isna(r.tmdb_id) or int(r.tmdb_id) not in set(tm["id"]):
            errors.append(f"{where}: tmdb_id {r.tmdb_id} is not a released TMDB film in range")
    for column in ("numbers_key", "tmdb_id"):
        twice = d[d[column].notna() & d[column].duplicated(keep=False)]
        for value, rows in twice.groupby(column)["row"]:
            errors.append(f"match_decisions.csv lines {rows.tolist()}: {column} {value} is used twice")
    if errors:
        raise ValueError("Bad hand-check decision(s):\n  " + "\n  ".join(errors))


def hand_matches(pairs: pd.DataFrame, num: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Rows for matches.csv forced by a "use" decision, scored for information only."""
    a = num.set_index("num_id").loc[pairs["num_id"], "norm"].to_numpy()
    b = tm.drop_duplicates("id").set_index("id").loc[pairs["id"], "norm"].to_numpy()
    cand = pairs.assign(title_score=[float(fuzz.token_sort_ratio(x, y)) for x, y in zip(a, b)])
    c = score(cand, num, tm.drop_duplicates("id"))
    c = c.assign(match_type="hand", runner_up_gap=np.nan, band="auto", review_reason="")
    return match_table(c).assign(decided_by="hand")


def apply_decisions(matches: pd.DataFrame, d: pd.DataFrame,
                    num: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Apply checked decisions to the rule-based matches. Runs last, after one-to-one."""
    if d.empty:
        return matches
    check_decisions(d, num, tm)
    m = matches.copy()
    current = m.set_index("numbers_key")["tmdb_id"]
    errors = []
    for r in d[d["decision"].isin(["accept", "reject"])].itertuples(index=False):
        if current.get(r.numbers_key) != int(r.tmdb_id):
            now = current.get(r.numbers_key, "nothing")
            errors.append(f"match_decisions.csv line {r.row} ({r.numbers_title}): cannot {r.decision} "
                          f"tmdb_id {int(r.tmdb_id)}: the film is matched to {now}")
    if errors:
        raise ValueError("Stale hand-check decision(s):\n  " + "\n  ".join(errors))

    accept = m["numbers_key"].isin(d.loc[d["decision"] == "accept", "numbers_key"])
    m.loc[accept, ["band", "review_reason", "decided_by"]] = ["auto", "", "hand"]

    use = d[d["decision"] == "use"]
    drop = (m["numbers_key"].isin(d.loc[d["decision"].isin(["reject", "use"]), "numbers_key"])
            | m["tmdb_id"].isin(use["tmdb_id"].astype(int)))   # frees the film that held it
    m = m[~drop]
    if len(use):
        pairs = pd.DataFrame({
            "num_id": use["numbers_key"].map(num.set_index("numbers_key")["num_id"]).to_numpy(),
            "id": use["tmdb_id"].astype(int).to_numpy()})
        m = pd.concat([m, hand_matches(pairs, num, tm)], ignore_index=True)
    return m.reset_index(drop=True)


# ---- hand-check sample for #13 ---------------------------------------------------

def audit_sample(matches: pd.DataFrame, seed: int = AUDIT_SEED) -> pd.DataFrame:
    """A stratified random sample of automatic matches, for a person to check against IMDb."""
    rules = matches[(matches["band"] == "auto") & (matches["decided_by"] == "rules")]
    parts = []
    for match_type, n in AUDIT_STRATA.items():
        pool = rules[rules["match_type"] == match_type]
        if len(pool) < n:
            raise ValueError(f"Only {len(pool)} auto '{match_type}' matches; the audit needs {n}")
        parts.append(pool.sample(n=n, random_state=seed))
    sample = pd.concat(parts, ignore_index=True)
    url = "https://www.imdb.com/title/" + sample["imdb_id"].astype("string") + "/"
    return sample[["numbers_key", "tmdb_id", "match_type", "title_num", "year_num", "title_tmdb",
                   "year_tmdb", "budget_num", "budget_tmdb", "score"]].assign(
        imdb_url=url.fillna(""), verdict="", note="")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--tmdb", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--min-match-rate", type=float, default=0.0,
                    help="fail (exit 1) if fewer than this share of films match, e.g. 0.8")
    ap.add_argument("--decisions", default=DECISIONS_FILE,
                    help="hand-check decisions applied last (default: %(default)s)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    num, tm, skipped = load(a.numbers, a.tmdb)
    first = one_to_one(score(candidates(num, tm), num, tm))
    rules = match_table(pd.concat([first, year_gap_matches(first, num, tm)], ignore_index=True))
    try:
        m = apply_decisions(rules, load_decisions(a.decisions), num, tm)
    except ValueError as err:   # a bad decisions file: show the message, not a traceback
        raise SystemExit(f"{err}\nFix {a.decisions} and rerun.") from None

    m.to_csv(out / "matches.csv", index=False)
    m[m["band"] == "review"].to_csv(out / "matches_to_review.csv", index=False)
    unmatched = num[~num["num_id"].isin(m["num_id"])]
    unmatched[UNMATCHED_COLUMNS].to_csv(out / "unmatched_numbers.csv", index=False)
    suggest_candidates(unmatched, tm, m).to_csv(out / "unmatched_suggestions.csv", index=False)
    audit = out / "match_audit.csv"
    if audit.exists():   # never overwrite verdicts someone has filled in
        print(f"Kept existing {audit.name} (delete it to draw a new sample)")
    else:
        try:
            audit_sample(m).to_csv(audit, index=False)
            print(f"Wrote {audit.name}: 20 automatic matches to check by hand")
        except ValueError as err:   # too few matches to sample (tiny test data): carry on
            print(f"Skipped {audit.name}: {err}")

    n = len(num)
    rate = len(m) / n
    print(f"The Numbers films: {n:,} (+{skipped:,} with no release date, skipped)")
    print(f"Matched:           {len(m):,} ({rate:.1%})")
    print(m.groupby(["band", "match_type"]).size().to_string())
    print(f"Unmatched:         {len(unmatched):,}  -> unmatched_numbers.csv")
    print(f"To review by hand: {(m.band == 'review').sum():,}  -> matches_to_review.csv")
    print(f"Decided by hand:   {(m.decided_by == 'hand').sum():,}  (from {a.decisions})")

    # Markdown report, used by CI for the run summary and the issue comment
    counts = m.groupby(["band", "match_type"]).size().reset_index(name="films")
    table = "\n".join(f"| {r.band} | {r.match_type} | {r.films:,} |" for r in counts.itertuples())
    review = m[m.band == "review"].sort_values("score").head(10)
    sample = "\n".join(f"| {r.title_num} ({r.year_num:.0f}) | {r.title_tmdb} ({r.year_tmdb:.0f}) | "
                       f"{r.match_type} | {r.budget_check} | {r.score} |" for r in review.itertuples())
    status = "✅ passed" if rate >= a.min_match_rate else "❌ below the minimum"
    (out / "match_report.md").write_text(f"""## Film matching report

| | |
|---|---|
| Films in The Numbers | {n:,} (+{skipped:,} with no release date, skipped) |
| Matched to TMDB | {len(m):,} ({rate:.1%}) |
| Accepted automatically | {(m.band == 'auto').sum():,} |
| **To review by hand** | **{(m.band == 'review').sum():,}** (`matches_to_review.csv`) |
| Unmatched | {len(unmatched):,} (`unmatched_numbers.csv`) |
| Decided by hand | {(m.decided_by == 'hand').sum():,} (`data/manual/match_decisions.csv`) |
| Match-rate check (min {a.min_match_rate:.0%}) | {status} |

| Band | Match type | Films |
|---|---|---|
{table}

### Lowest-scoring matches to review
| The Numbers | TMDB | Type | Budgets | Score |
|---|---|---|---|---|
{sample or "| none | | | | |"}
""", encoding="utf-8")

    if rate < a.min_match_rate:
        raise SystemExit(f"Match rate {rate:.1%} is below the minimum {a.min_match_rate:.0%}")


if __name__ == "__main__":
    main()
