"""Clean and join the raw film data into one analysis-ready table.

Run from the repo root:
    python -m src.clean

Reads:
    data/raw/TMDB_movie_dataset_v11.csv   (Kaggle: Full TMDB Movies Dataset)
    data/raw/the_numbers_movie_budgets_2022.csv
    data/raw/CPIAUCSL.csv                 (FRED: US CPI, monthly)
Writes:
    data/processed/films_clean.csv

Each step is a small function so it can be tested on its own (see tests/test_clean.py).
The run prints a row count after each step, plus run time, so you can see where films drop out.
"""

import logging
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("clean")

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
TMDB_FILE = RAW / "TMDB_movie_dataset_v11.csv"
NUMBERS_FILE = RAW / "the_numbers_movie_budgets_2022.csv"
CPI_FILE = RAW / "CPIAUCSL.csv"

FIRST_YEAR, LAST_YEAR = 2000, 2026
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


# ---------- Step 1-3: load and tidy each source ----------

def check_columns(found, required, source: str) -> None:
    """Stop early, with a clear message, if a raw file is missing columns we rely on."""
    missing = [c for c in required if c not in set(found)]
    if missing:
        raise ValueError(
            f"{source} is missing column(s) {missing}. "
            f"Columns found: {list(found)}. Check you downloaded the right file."
        )


def load_tmdb(path: Path) -> pd.DataFrame:
    """Load TMDB, keep released films in the study window."""
    header = pd.read_csv(path, nrows=0).columns
    check_columns(header, TMDB_COLUMNS, path.name)
    df = pd.read_csv(path, usecols=TMDB_COLUMNS, low_memory=False)
    log.info("TMDB loaded: %s films", f"{len(df):,}")
    df = df.rename(columns={"id": "tmdb_id"})
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df = add_date_parts(df, "release_date")
    in_window = df["release_year"].between(FIRST_YEAR, LAST_YEAR)
    df = df[(df["status"] == "Released") & in_window].copy()
    log.info("TMDB released, %s-%s: %s films", FIRST_YEAR, LAST_YEAR, f"{len(df):,}")
    return df


def load_numbers(path: Path) -> pd.DataFrame:
    """Load The Numbers snapshot, rename its columns and turn '$1,000' text into numbers."""
    df = pd.read_csv(path)
    simple = {c: re.sub(r"[^a-z]", "", c.lower()) for c in df.columns}
    df = df.rename(columns={c: NUMBERS_COLUMNS[s] for c, s in simple.items() if s in NUMBERS_COLUMNS})
    check_columns(df.columns, NUMBERS_COLUMNS.values(), path.name)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce", format="mixed")
    df = add_date_parts(df, "release_date")
    for column in NUMBERS_MONEY:
        df[column] = to_money(df[column])
    log.info("The Numbers loaded: %s films", f"{len(df):,}")
    return zeros_to_missing(df, NUMBERS_MONEY)


def load_cpi(path: Path) -> pd.Series:
    """Annual average CPI by year, from FRED's monthly CSV (first column = date, second = value)."""
    df = pd.read_csv(path)
    df.columns = ["date", "cpi"]
    df["year"] = pd.to_datetime(df["date"]).dt.year
    return df.groupby("year")["cpi"].mean()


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


def title_key(title) -> str:
    """Normalise a title so the same film matches across sources.

    'Spider-Man: No Way Home' -> 'spidermannowayhome'
    """
    if pd.isna(title):
        return ""
    text = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


# ---------- Step 4-5: match and join ----------

def join_sources(tmdb: pd.DataFrame, numbers: pd.DataFrame) -> pd.DataFrame:
    """Left-join TMDB to The Numbers on title key + release year."""
    tmdb = tmdb.assign(title_key=tmdb["title"].map(title_key))
    numbers = (
        numbers.assign(title_key=numbers["title"].map(title_key))
        .drop_duplicates(["title_key", "release_year"])
        [["title_key", "release_year", "tn_budget", "tn_domestic_gross", "tn_worldwide_gross"]]
    )
    joined = tmdb.merge(numbers, on=["title_key", "release_year"], how="left",
                        validate="many_to_one", indicator=True)
    joined["matched"] = joined.pop("_merge").eq("both")
    log.info("Joined: %s films, %s matched to The Numbers",
             f"{len(joined):,}", f"{joined['matched'].sum():,}")
    return joined


# ---------- Step 6-7: source of truth and data rules ----------

def choose_money_source(df: pd.DataFrame) -> pd.DataFrame:
    """The Numbers wins for money; TMDB fills the gaps."""
    df = zeros_to_missing(df, ["budget", "revenue"])
    has_tn = df["tn_budget"].notna() & df["tn_worldwide_gross"].notna()
    df["money_source"] = np.where(has_tn, "the_numbers", "tmdb")
    df["budget"] = np.where(has_tn, df["tn_budget"], df["budget"])
    df["worldwide_gross"] = np.where(has_tn, df["tn_worldwide_gross"], df["revenue"])
    df["domestic_gross"] = np.where(has_tn, df["tn_domestic_gross"], np.nan)
    return df


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unknown money, implausible budgets and duplicate films."""
    df = df.dropna(subset=["budget", "worldwide_gross"])
    log.info("With known budget and gross: %s films", f"{len(df):,}")
    df = df[df["budget"] >= MIN_BUDGET]
    log.info("Budget at least $%s: %s films", f"{MIN_BUDGET:,}", f"{len(df):,}")
    df = df.drop_duplicates("tmdb_id")
    log.info("After removing duplicates: %s films", f"{len(df):,}")
    return df


# ---------- Step 8-9: inflation and metrics ----------

def adjust_for_inflation(df: pd.DataFrame, cpi: pd.Series) -> pd.DataFrame:
    """Restate money in the latest year's dollars."""
    df = df.copy()
    no_cpi = sorted(set(df["release_year"].dropna()) - set(cpi.index))
    if no_cpi:
        log.warning("No CPI for year(s) %s: real values will be empty. Update CPIAUCSL.csv.", no_cpi)
    factor = cpi.iloc[-1] / df["release_year"].map(cpi)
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


def build(tmdb: pd.DataFrame, numbers: pd.DataFrame, cpi: pd.Series) -> pd.DataFrame:
    """The whole pipeline, as one readable chain."""
    return (
        tmdb
        .assign(
            primary_genre=lambda d: d["genres"].map(first_item),
            primary_company=lambda d: d["production_companies"].map(first_item),
        )
        .pipe(join_sources, numbers)
        .pipe(choose_money_source)
        .pipe(apply_rules)
        .pipe(adjust_for_inflation, cpi)
        .pipe(add_metrics)
        [OUTPUT_COLUMNS]
        .sort_values(["release_year", "title"])
        .reset_index(drop=True)
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()

    missing = [p for p in (TMDB_FILE, NUMBERS_FILE, CPI_FILE) if not p.exists()]
    if missing:
        raise SystemExit(f"Raw file(s) not found: {[str(p) for p in missing]}. "
                         "See the Data section of the README.")

    tmdb = load_tmdb(TMDB_FILE)
    log.info("TMDB table in memory: %.0f MB", tmdb.memory_usage(deep=True).sum() / 1e6)
    numbers = load_numbers(NUMBERS_FILE)
    cpi = load_cpi(CPI_FILE)

    films = build(tmdb, numbers, cpi)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    films.to_csv(PROCESSED / "films_clean.csv", index=False)
    log.info("Wrote %s films to %s; %.0f%% matched to The Numbers. Took %.1fs.",
             f"{len(films):,}", PROCESSED / "films_clean.csv",
             100 * films["matched"].mean(), time.perf_counter() - start)


if __name__ == "__main__":
    main()
