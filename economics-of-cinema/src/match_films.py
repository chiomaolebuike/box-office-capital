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
  6. Write matches, unmatched films and a short report.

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
    lo, hi = num["year"].min() - 1, num["year"].max() + 1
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


def candidates(num: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    out = []
    # passes 1-2: exact normalised title (title or original_title), year gap 0 or 1
    keys = pd.concat([tm[["id", "year", "norm"]],
                      tm[["id", "year", "norm_orig"]].rename(columns={"norm_orig": "norm"})])
    keys = keys[keys["norm"] != ""].drop_duplicates()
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
    exact_ids = set(pd.concat(out)["num_id"])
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
    cand = pd.concat(out, ignore_index=True)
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
    c["match_type"] = np.select([(c["title_score"] == 100) & (c["year_diff"] == 0),
                                 c["title_score"] == 100], ["exact", "year_pm1"], "fuzzy")
    return c


def one_to_one(c: pd.DataFrame) -> pd.DataFrame:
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
    # runner-up gap: a close second candidate means the pick is ambiguous
    second = c.groupby("num_id")["score"].apply(lambda s: s.iloc[1] if len(s) > 1 else np.nan)
    m["runner_up_gap"] = (m["score"] - m["num_id"].map(second)).round(1)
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


def match_table(m: pd.DataFrame) -> pd.DataFrame:
    """The columns written to matches.csv and matches_to_review.csv, in a fixed order."""
    out = m[list(MATCH_COLUMNS)].rename(columns=MATCH_COLUMNS).reset_index(drop=True)
    return out.astype({"year_num": "Int64", "year_tmdb": "Int64", "year_diff": "Int64"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--tmdb", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--min-match-rate", type=float, default=0.0,
                    help="fail (exit 1) if fewer than this share of films match, e.g. 0.8")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    num, tm, skipped = load(a.numbers, a.tmdb)
    m = one_to_one(score(candidates(num, tm), num, tm))

    matches = match_table(m)
    matches.to_csv(out / "matches.csv", index=False)
    matches[matches["band"] == "review"].to_csv(out / "matches_to_review.csv", index=False)
    unmatched = num[~num["num_id"].isin(m["num_id"])]
    unmatched[UNMATCHED_COLUMNS].to_csv(out / "unmatched_numbers.csv", index=False)

    n = len(num)
    rate = len(m) / n
    print(f"The Numbers films: {n:,} (+{skipped:,} with no release date, skipped)")
    print(f"Matched:           {len(m):,} ({rate:.1%})")
    print(m.groupby(["band", "match_type"]).size().to_string())
    print(f"Unmatched:         {len(unmatched):,}  -> unmatched_numbers.csv")
    print(f"To review by hand: {(m.band == 'review').sum():,}  -> matches_to_review.csv")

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
