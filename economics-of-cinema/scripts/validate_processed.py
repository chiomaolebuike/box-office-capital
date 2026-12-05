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
    "real_gross",
    "gross_multiple",
    "breakeven_flag",
    "domestic_share",
    "budget_tier",
    "money_source",
]

# Columns that must never be empty.
KEY_COLUMNS = ["tmdb_id", "title", "release_year", "budget", "worldwide_gross",
               "real_budget", "real_gross", "money_source"]

# The decided rules (kept equal to src/clean.py by tests/test_validate_processed.py).
MIN_BUDGET = 10_000
FIRST_YEAR, LAST_YEAR = 2000, 2024
BASE_YEAR = 2024                       # real_* columns are in 2024 dollars
BREAKEVEN_MULTIPLE = 2.5
MONEY_SOURCES = {"the_numbers", "tmdb"}
MONEY_COLUMNS = ["budget", "worldwide_gross", "domestic_gross"]

# real_* values are rounded to whole dollars, so inflation factors are compared on
# figures of at least $10,000, where rounding moves them by under 0.01%.
FACTOR_MIN_VALUE = 10_000
FACTOR_TOLERANCE = 1e-4


def inflation_errors(df: pd.DataFrame) -> list[str]:
    """Check real_* are nominal money restated in BASE_YEAR dollars.

    Without the CPI file, two things still have to hold: a film released in the base
    year has real = nominal, and all films released in the same year share one factor
    (real / nominal) for both budget and gross.
    """
    errors = []
    base = df[df["release_year"] == BASE_YEAR]
    off = ((base["real_budget"] - base["budget"]).abs() > 1) |           ((base["real_gross"] - base["worldwide_gross"]).abs() > 1)
    if off.any():
        errors.append(f"{off.sum()} film(s) from {BASE_YEAR} have real_* different from nominal "
                      f"money: real_* must be in {BASE_YEAR} dollars")

    factors = pd.concat([
        pd.DataFrame({"year": df["release_year"], "factor": df["real_budget"] / df["budget"]})
        [df["budget"] >= FACTOR_MIN_VALUE],
        pd.DataFrame({"year": df["release_year"], "factor": df["real_gross"] / df["worldwide_gross"]})
        [df["worldwide_gross"] >= FACTOR_MIN_VALUE],
    ]).dropna()
    spread = factors.groupby("year")["factor"].agg(lambda f: f.max() / f.min() - 1)
    uneven = sorted(int(y) for y in spread[spread > FACTOR_TOLERANCE].index)
    if uneven:
        errors.append(f"real_* use more than one inflation factor within year(s) {uneven}")
    return errors


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of rule violations. An empty list means the data passes."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]

    errors = []

    nulls = df[KEY_COLUMNS].isna().sum()
    for column, count in nulls[nulls > 0].items():
        errors.append(f"{count} empty value(s) in key column '{column}'")

    not_positive = {c: int((df[c] <= 0).sum()) for c in MONEY_COLUMNS}
    for column, count in not_positive.items():
        if count:
            errors.append(f"{count} value(s) of 0 or less in '{column}' (unknown money must be empty)")

    bad_source = sorted(set(df["money_source"].dropna()) - MONEY_SOURCES)
    if bad_source:
        errors.append(f"money_source has value(s) {bad_source}; allowed: {sorted(MONEY_SOURCES)}")

    errors += inflation_errors(df)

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
