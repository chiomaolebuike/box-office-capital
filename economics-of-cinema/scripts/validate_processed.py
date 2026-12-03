"""Check that the cleaned output follows the project's data rules.

Usage:
    python scripts/validate_processed.py data/processed/films_clean.csv

Exits with code 1 (which fails the GitHub Actions check) if any rule is broken.
"""

import sys

import pandas as pd

REQUIRED_COLUMNS = [
    "tmdb_id",
    "title",
    "release_year",
    "release_month",
    "primary_genre",
    "budget",
    "worldwide_gross",
    "domestic_gross",
    "real_budget",
    "gross_multiple",
    "breakeven_flag",
    "domestic_share",
    "budget_tier",
    "money_source",
]

# Columns that must never be empty.
KEY_COLUMNS = ["tmdb_id", "title", "release_year", "budget", "worldwide_gross"]

MIN_BUDGET = 10_000
FIRST_YEAR, LAST_YEAR = 2000, 2026
BREAKEVEN_MULTIPLE = 2.5


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of rule violations. An empty list means the data passes."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]

    errors = []

    nulls = df[KEY_COLUMNS].isna().sum()
    for column, count in nulls[nulls > 0].items():
        errors.append(f"{count} empty value(s) in key column '{column}'")

    duplicates = df["tmdb_id"].duplicated().sum()
    if duplicates:
        errors.append(f"{duplicates} duplicate film(s) by tmdb_id")

    low_budget = (df["budget"] < MIN_BUDGET).sum()
    if low_budget:
        errors.append(f"{low_budget} budget(s) under ${MIN_BUDGET:,}")

    out_of_range = (~df["release_year"].between(FIRST_YEAR, LAST_YEAR)).sum()
    if out_of_range:
        errors.append(f"{out_of_range} release year(s) outside {FIRST_YEAR}-{LAST_YEAR}")

    expected_multiple = df["worldwide_gross"] / df["budget"]
    wrong_multiple = (~((df["gross_multiple"] - expected_multiple).abs() < 0.01)).sum()
    if wrong_multiple:
        errors.append(f"{wrong_multiple} gross_multiple value(s) don't equal gross / budget")

    expected_flag = df["gross_multiple"] >= BREAKEVEN_MULTIPLE
    wrong_flag = (df["breakeven_flag"].astype(bool) != expected_flag).sum()
    if wrong_flag:
        errors.append(f"{wrong_flag} breakeven_flag value(s) don't match multiple >= {BREAKEVEN_MULTIPLE}")

    share = df["domestic_share"].dropna()
    bad_share = (~share.between(0, 1)).sum()
    if bad_share:
        errors.append(f"{bad_share} domestic_share value(s) outside 0-1")

    return errors


def main(path: str) -> int:
    df = pd.read_csv(path)
    errors = validate(df)
    if errors:
        print(f"FAILED: {path} breaks {len(errors)} rule(s):")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"PASSED: {path} ({len(df):,} films) follows all data rules.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/validate_processed.py <path-to-csv>")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
