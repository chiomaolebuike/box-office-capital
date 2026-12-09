"""Helpers the notebooks share: display settings, where charts go, and writing dashboard tables."""

from pathlib import Path

import pandas as pd

from src.clean import PROCESSED, PROJECT

ASSETS = PROJECT / "assets"            # charts used in the README
EXPORT_DECIMALS = 4                    # dashboard tables are rounded to this many decimals


def number_format(digits: int = 4):
    """Big numbers with thousands separators, small ones to `digits` significant figures."""
    return lambda x: f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.{digits}g}"


def set_display(digits: int = 4, rows: int | None = None, colwidth: int | None = None,
                width: int | None = None) -> None:
    """The notebooks' pandas display settings: up to 30 columns and `number_format(digits)`.

    `rows`, `colwidth` and `width` raise pandas' limits on rows shown, characters per cell
    and line width; left out, pandas' defaults apply.
    """
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", number_format(digits))
    for option, value in [("max_rows", rows), ("max_colwidth", colwidth), ("width", width)]:
        if value is not None:
            pd.set_option(f"display.{option}", value)


def export_tables(tables: dict[str, pd.DataFrame], index: bool = True,
                  folder: Path = PROCESSED) -> dict[str, int]:
    """Write each table to `folder`/name, rounded to EXPORT_DECIMALS, and print its row count.

    Keep `index=True` for tables whose index is a column the dashboard needs (a year, a tier).
    Returns {name: rows}.
    """
    rows = {}
    for name, table in tables.items():
        table.round(EXPORT_DECIMALS).to_csv(folder / name, index=index)
        rows[name] = len(table)
        print(f"data/processed/{name}: {len(table)} rows")
    return rows
