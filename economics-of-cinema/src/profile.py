"""Describe a table column by column: the numbers behind docs/data_dictionary.md.

    from src.profile import profile_table
    profile_table(pd.read_csv("data/processed/films_clean.csv"))

One row per column: its type, how much is missing, its range (numbers) or an example
(text), and how many distinct values it has.
"""

import pandas as pd

PROFILE_COLUMNS = ["column", "type", "missing_pct", "min", "max", "example", "unique"]


def column_type(values: pd.Series) -> str:
    """A plain-English type name: integer, number, boolean, date or text."""
    if pd.api.types.is_bool_dtype(values):
        return "boolean"
    if pd.api.types.is_integer_dtype(values):
        return "integer"
    if pd.api.types.is_float_dtype(values):
        # Read from CSV, an integer column with gaps comes back as float.
        whole = values.dropna()
        return "integer" if len(whole) and (whole == whole.round()).all() else "number"
    if pd.api.types.is_datetime64_any_dtype(values):
        return "date"
    known = values.dropna()
    if len(known) and known.isin([True, False]).all():
        return "boolean"
    return "text"


def profile_column(name: str, values: pd.Series) -> dict:
    kind = column_type(values)
    known = values.dropna()
    row = {
        "column": name,
        "type": kind,
        "missing_pct": round(100 * values.isna().mean(), 1) if len(values) else 0.0,
        "min": None,
        "max": None,
        "example": None,
        "unique": int(known.nunique()),
    }
    if len(known) and kind in {"integer", "number", "date"}:
        row["min"], row["max"] = known.min(), known.max()
    elif len(known):
        row["example"] = known.mode().iloc[0] if kind == "boolean" else known.iloc[0]
    return row


def profile_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per column: type, missing %, min and max (numbers, dates) or an example, unique values."""
    rows = [profile_column(name, df[name]) for name in df.columns]
    # Built as object so each value keeps its own type: a year stays 2000, not 2000.0.
    out = pd.DataFrame(rows, columns=PROFILE_COLUMNS, dtype=object)
    return out.astype({"missing_pct": float, "unique": int})
