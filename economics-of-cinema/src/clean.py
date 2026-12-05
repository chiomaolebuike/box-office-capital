"""Clean and join the raw film data into one analysis-ready table.

Run from the repo root:
    python -m src.clean

Reads:
    data/raw/TMDB_movie_dataset_v11.csv   (Kaggle: Full TMDB Movies Dataset)
    data/raw/the_numbers_movie_budgets_2022.csv
    data/raw/CPIAUCSL.csv                 (FRED: US CPI, monthly)
    data/processed/matches.csv            (from src/match_films.py: run that first)
Writes:
    data/processed/films_clean.csv

Each step is a small function so it can be tested on its own (see tests/test_clean.py).
The run prints a row count after each step, plus run time, so you can see where films drop out.
pipeline_stages() and funnel() give the same counts as a table (notebooks/00_data_cleaning.ipynb).
Paths are relative to the project folder, so this works from any working directory.
"""

import logging
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("clean")

PROJECT = Path(__file__).resolve().parents[1]   # economics-of-cinema/
RAW = PROJECT / "data" / "raw"
PROCESSED = PROJECT / "data" / "processed"
TMDB_FILE = RAW / "TMDB_movie_dataset_v11.csv"
NUMBERS_FILE = RAW / "the_numbers_movie_budgets_2022.csv"
CPI_FILE = RAW / "CPIAUCSL.csv"
MATCHES_FILE = PROCESSED / "matches.csv"
FILMS_FILE = PROCESSED / "films_clean.csv"

FIRST_YEAR, LAST_YEAR = 2000, 2024  # study window: films released 2000-2024
BASE_YEAR = 2024                    # all real_* money is in 2024 dollars
MIN_BUDGET = 10_000
BREAKEVEN_MULTIPLE = 2.5

# Only the TMDB columns we need: loading fewer columns keeps memory low on a ~1M-row file.
TMDB_COLUMNS = [
    "id", "title", "status", "release_date", "budget", "revenue",
    "runtime", "genres", "production_companies", "original_language",
]

BUDGET_TIERS = [0, 10e6, 50e6, 100e6, 200e6, np.inf]
TIER_LABELS = ["Under $10M", "$10-50M", "$50-100M", "$100-200M", "$200M+"]

# The Numbers exports name columns in different ways ("ReleaseDate", "Release Date",
# "release_date"), so columns are matched on a simplified name: lowercase, letters only.
NUMBERS_COLUMNS = {
    "releasedate": "release_date",
    "movie": "title",
    "productionbudget": "tn_budget",
    "domesticgross": "tn_domestic_gross",
    "worldwidegross": "tn_worldwide_gross",
}
NUMBERS_MONEY = ["tn_budget", "tn_domestic_gross", "tn_worldwide_gross"]
MATCH_COLUMNS = ["numbers_key", "tmdb_id", "band"]


# ---------- Step 1-3: load and tidy each source ----------

def check_columns(found, required, source: str) -> None:
    """Stop early, with a clear message, if a raw file is missing columns we rely on."""
    missing = [c for c in required if c not in set(found)]
    if missing:
        raise ValueError(
            f"{source} is missing column(s) {missing}. "
            f"Columns found: {list(found)}. Check you downloaded the right file."
        )


def read_tmdb(path: Path = TMDB_FILE) -> pd.DataFrame:
    """Every film in TMDB, with only the columns we use and the release date parsed."""
    header = pd.read_csv(path, nrows=0).columns
    check_columns(header, TMDB_COLUMNS, path.name)
    df = pd.read_csv(path, usecols=TMDB_COLUMNS, low_memory=False)
    log.info("TMDB loaded: %s films", f"{len(df):,}")
    df = df.rename(columns={"id": "tmdb_id"})
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    return add_date_parts(df, "release_date")


def released_in_window(df: pd.DataFrame) -> pd.DataFrame:
    """Keep films TMDB marks as released, in the study window."""
    in_window = df["release_year"].between(FIRST_YEAR, LAST_YEAR)
    df = df[(df["status"] == "Released") & in_window].copy()
    log.info("TMDB released, %s-%s: %s films", FIRST_YEAR, LAST_YEAR, f"{len(df):,}")
    return df


def load_tmdb(path: Path = TMDB_FILE) -> pd.DataFrame:
    """Load TMDB, keep released films in the study window."""
    return released_in_window(read_tmdb(path))


def load_numbers(path: Path = NUMBERS_FILE) -> pd.DataFrame:
    """Load The Numbers snapshot, rename its columns and turn '$1,000' text into numbers."""
    df = pd.read_csv(path)
    simple = {c: re.sub(r"[^a-z]", "", c.lower()) for c in df.columns}
    df = df.rename(columns={c: NUMBERS_COLUMNS[s] for c, s in simple.items() if s in NUMBERS_COLUMNS})
    check_columns(df.columns, NUMBERS_COLUMNS.values(), path.name)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce", format="mixed")
    df = add_date_parts(df, "release_date")
    df["numbers_key"] = numbers_key(df["title"], df["release_date"])
    for column in NUMBERS_MONEY:
        df[column] = to_money(df[column])
    log.info("The Numbers loaded: %s films", f"{len(df):,}")
    return zeros_to_missing(df, NUMBERS_MONEY)


def load_matches(path: Path = MATCHES_FILE) -> pd.DataFrame:
    """Load the film links written by src/match_films.py."""
    df = pd.read_csv(path)
    check_columns(df.columns, MATCH_COLUMNS, path.name)
    return df


def load_cpi(path: Path = CPI_FILE) -> pd.Series:
    """Annual average CPI by year, from FRED's monthly CSV (first column = date, second = value)."""
    df = pd.read_csv(path)
    df.columns = ["date", "cpi"]
    df["year"] = pd.to_datetime(df["date"]).dt.year
    return df.groupby("year")["cpi"].mean()


def load_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """All inputs, from their usual places: (every TMDB film, The Numbers, matches, CPI).

    TMDB is returned whole (about 1.5M rows, ~0.5 GB), so the funnel can start from it.
    """
    return read_tmdb(), load_numbers(), load_matches(), load_cpi()


def load_films(path: Path = FILMS_FILE) -> pd.DataFrame:
    """The finished analysis table, with budget_tier as an ordered category."""
    df = pd.read_csv(path)
    df["budget_tier"] = pd.Categorical(df["budget_tier"], categories=TIER_LABELS, ordered=True)
    return df


# ---------- Small reusable helpers ----------

def to_money(values: pd.Series) -> pd.Series:
    """'$35,000,000' -> 35000000.0. Plain numbers pass through; anything unreadable becomes NaN."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    cleaned = values.astype("string").str.replace(r"[$,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def zeros_to_missing(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """A budget or gross of 0 (or below 0, which TMDB occasionally has) means 'unknown'."""
    df = df.copy()
    df[columns] = df[columns].mask(df[columns] <= 0)
    return df


def add_date_parts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    df = df.copy()
    df["release_year"] = df[column].dt.year.astype("Int64")
    df["release_month"] = df[column].dt.month.astype("Int64")
    return df


def first_item(value) -> str | None:
    """'Action, Adventure' -> 'Action'. Used for genres and production companies."""
    if pd.isna(value) or not str(value).strip():
        return None
    return str(value).split(",")[0].strip()


ROMAN = {"ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7", "viii": "8"}


def normalise(title) -> str:
    """Normalise a title so the same film matches across sources.

    Case, accents, apostrophes, a trailing "…", "&" -> "and", II -> 2, dashes and a leading
    "The"/"A"/"An" are all ignored: "The Lion King II & Co…" -> "lion king 2 and co".
    """
    if not isinstance(title, str):
        return ""
    t = re.sub(r"['\u2019\u2018`]", "", title)            # Jones’s / Jones's -> Joness
    t = re.sub(r"(\u2026|\.\.\.)\s*$", "", t)              # drop a trailing ellipsis
    t = re.sub(r"[\u2010-\u2015\u2212]", " ", t)           # Impossible\u2014Fallout: dashes split words
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = t.lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    words = [ROMAN.get(w, w) for w in t.split()]
    if words and words[0] in {"the", "a", "an"}:
        words = words[1:]
    return " ".join(words)


def numbers_key(titles: pd.Series, dates: pd.Series) -> pd.Series:
    """Stable id for a film from The Numbers: normalised title + "|" + release date.

    ("The Lion King", 2019-07-19) -> "lion king|2019-07-19". Empty if the date is unknown.
    """
    day = pd.to_datetime(dates, errors="coerce").dt.strftime("%Y-%m-%d")
    return (titles.map(normalise) + "|" + day).where(day.notna())


# ---------- Step 4-5: match and join ----------

def accepted_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """The links clean.py trusts: band "auto" only.

    Review rows become "auto" in matches.csv once they are accepted in
    data/manual/match_decisions.csv, so this one filter covers both.
    """
    links = matches.loc[matches["band"] == "auto", ["numbers_key", "tmdb_id"]]
    for column in ("numbers_key", "tmdb_id"):
        repeated = links.loc[links[column].duplicated(), column]
        if len(repeated):
            raise ValueError(f"matches.csv links {column} more than once: {repeated.tolist()[:10]}")
    return links


def join_sources(tmdb: pd.DataFrame, numbers: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Left-join TMDB to The Numbers through matches.csv: tmdb_id -> numbers_key -> money."""
    links = accepted_matches(matches)
    money = numbers.dropna(subset=["numbers_key"])[["numbers_key", *NUMBERS_MONEY]]
    linked = links.merge(money, on="numbers_key", how="left", validate="one_to_one", indicator=True)
    stale = linked.loc[linked["_merge"] == "left_only", "numbers_key"]
    if len(stale):
        raise ValueError(f"{len(stale)} film(s) in matches.csv are not in The Numbers file, "
                         f"e.g. {stale.tolist()[:5]}. Rerun src/match_films.py.")
    joined = tmdb.merge(linked.drop(columns="_merge"), on="tmdb_id", how="left",
                        validate="many_to_one")
    joined.index = tmdb.index   # a left many-to-one merge keeps rows and order: keep TMDB's row ids
    joined["matched"] = joined["numbers_key"].notna()
    log.info("Joined: %s films, %s matched to The Numbers",
             f"{len(joined):,}", f"{joined['matched'].sum():,}")
    return joined


# ---------- Step 6-7: source of truth and data rules ----------

def choose_money_source(df: pd.DataFrame) -> pd.DataFrame:
    """The Numbers is the source of truth for money: a matched film always takes its money
    from The Numbers (unknown stays unknown). TMDB money is used only for unmatched films."""
    df = zeros_to_missing(df, ["budget", "revenue"])
    has_tn = df["matched"].astype(bool)
    df["money_source"] = np.where(has_tn, "the_numbers", "tmdb")
    df["budget"] = np.where(has_tn, df["tn_budget"], df["budget"])
    df["worldwide_gross"] = np.where(has_tn, df["tn_worldwide_gross"], df["revenue"])
    df["domestic_gross"] = np.where(has_tn, df["tn_domestic_gross"], np.nan)
    return df


def known_money(df: pd.DataFrame) -> pd.DataFrame:
    """Keep films whose budget and worldwide gross are both known."""
    df = df.dropna(subset=["budget", "worldwide_gross"])
    log.info("With known budget and gross: %s films", f"{len(df):,}")
    return df


def plausible_budget(df: pd.DataFrame) -> pd.DataFrame:
    """Drop budgets under $10,000: usually millions typed as units."""
    df = df[df["budget"] >= MIN_BUDGET]
    log.info("Budget at least $%s: %s films", f"{MIN_BUDGET:,}", f"{len(df):,}")
    return df


def drop_duplicate_films(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("tmdb_id")
    log.info("After removing duplicates: %s films", f"{len(df):,}")
    return df


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unknown money, implausible budgets and duplicate films."""
    return df.pipe(known_money).pipe(plausible_budget).pipe(drop_duplicate_films)


# ---------- Step 8-9: inflation and metrics ----------

def adjust_for_inflation(df: pd.DataFrame, cpi: pd.Series, base_year: int = BASE_YEAR) -> pd.DataFrame:
    """Restate money in base_year dollars (2024), using the annual average CPI."""
    if base_year not in cpi.index:
        raise ValueError(f"CPI has no value for the base year {base_year}. "
                         "Update data/raw/CPIAUCSL.csv (python -m src.download_data).")
    df = df.copy()
    no_cpi = sorted(set(df["release_year"].dropna()) - set(cpi.index))
    if no_cpi:
        log.warning("No CPI for year(s) %s: real values will be empty. Update CPIAUCSL.csv.", no_cpi)
    factor = cpi.loc[base_year] / df["release_year"].map(cpi)
    df["real_budget"] = (df["budget"] * factor).round(0)
    df["real_gross"] = (df["worldwide_gross"] * factor).round(0)
    return df


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gross_multiple"] = (df["worldwide_gross"] / df["budget"]).round(4)
    df["breakeven_flag"] = df["gross_multiple"] >= BREAKEVEN_MULTIPLE
    df["domestic_share"] = (df["domestic_gross"] / df["worldwide_gross"]).round(4)
    df["budget_tier"] = pd.cut(df["real_budget"], BUDGET_TIERS, labels=TIER_LABELS, right=False)
    return df


OUTPUT_COLUMNS = [
    "tmdb_id", "title", "release_year", "release_month", "primary_genre", "primary_company",
    "runtime", "original_language", "budget", "worldwide_gross", "domestic_gross",
    "real_budget", "real_gross", "gross_multiple", "breakeven_flag", "domestic_share",
    "budget_tier", "money_source", "matched",
]


def build(tmdb: pd.DataFrame, numbers: pd.DataFrame, matches: pd.DataFrame,
          cpi: pd.Series) -> pd.DataFrame:
    """The whole pipeline, as one readable chain."""
    return (
        tmdb
        .assign(
            primary_genre=lambda d: d["genres"].map(first_item),
            primary_company=lambda d: d["production_companies"].map(first_item),
        )
        .pipe(join_sources, numbers, matches)
        .pipe(choose_money_source)
        .pipe(apply_rules)
        .pipe(adjust_for_inflation, cpi)
        .pipe(add_metrics)
        [OUTPUT_COLUMNS]
        .sort_values(["release_year", "title"])
        .reset_index(drop=True)
    )


# ---------- The funnel: films left after each step ----------

def pipeline_stages(tmdb_all: pd.DataFrame, numbers: pd.DataFrame,
                    matches: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The table after each step that drops films, in order, using the same functions as build().

    Starts from every TMDB film (read_tmdb, not load_tmdb). From "Released 2000-2024" on,
    each table has `matched` and `money_source`. Inflation and metrics drop no films, so the
    last stage has as many rows as films_clean.csv.
    """
    released = choose_money_source(join_sources(released_in_window(tmdb_all), numbers, matches))
    known = known_money(released)
    plausible = plausible_budget(known)
    return {
        "TMDB, all films": tmdb_all,
        f"Released {FIRST_YEAR}–{LAST_YEAR}": released,
        "Known budget and gross": known,
        f"Budget ≥ ${MIN_BUDGET // 1000}K": plausible,
        "Final table": drop_duplicate_films(plausible),
    }


def funnel(stages: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Films left after each step, split into matched to The Numbers or not (where known)."""
    rows = []
    for step, df in stages.items():
        matched = int(df["matched"].sum()) if "matched" in df else pd.NA
        rows.append({"step": step, "films": len(df), "matched": matched,
                     "not_matched": len(df) - matched if "matched" in df else pd.NA})
    return pd.DataFrame(rows).astype({"matched": "Int64", "not_matched": "Int64"})


def dropped_rows(stages: dict[str, pd.DataFrame], step: str) -> pd.DataFrame:
    """The films that the given step removed: in the stage before it, not in it."""
    names = list(stages)
    before = stages[names[names.index(step) - 1]]
    return before[~before.index.isin(stages[step].index)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()

    missing = [p for p in (TMDB_FILE, NUMBERS_FILE, CPI_FILE) if not p.exists()]
    if missing:
        raise SystemExit(f"Raw file(s) not found: {[str(p) for p in missing]}. "
                         "See the Data section of the README.")
    if not MATCHES_FILE.exists():
        raise SystemExit(f"{MATCHES_FILE} not found. Run src/match_films.py first (see How to Run).")

    tmdb = load_tmdb(TMDB_FILE)
    log.info("TMDB table in memory: %.0f MB", tmdb.memory_usage(deep=True).sum() / 1e6)
    numbers = load_numbers(NUMBERS_FILE)
    matches = load_matches(MATCHES_FILE)
    cpi = load_cpi(CPI_FILE)

    films = build(tmdb, numbers, matches, cpi)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    films.to_csv(FILMS_FILE, index=False)
    log.info("Wrote %s films to %s; %.0f%% matched to The Numbers. Took %.1fs.",
             f"{len(films):,}", FILMS_FILE.relative_to(PROJECT),
             100 * films["matched"].mean(), time.perf_counter() - start)


if __name__ == "__main__":
    main()
