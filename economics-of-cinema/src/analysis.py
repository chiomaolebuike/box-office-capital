"""The numbers behind Act I (does spending more buy success?) and Act II (which bets are riskiest?).

    from src.analysis import tier_summary, genre_tier_grid
    from src.clean import load_films
    tier_summary(load_films())

Every function takes the films table (`load_films()`, or any slice of it) and returns a
small table for a notebook to show or chart. The notebooks only call these.

Medians and percentiles only, never means: `gross_multiple` runs from 0 to 10,000, so one
freak result moves a mean more than a thousand ordinary films do. (Domestic share is
bounded between 0 and 1, so its mean is also given, for the SQL check.)

The SQL queries in `sql/` compute the counts, hit rates and flop rates again, in SQLite,
so the notebooks can check the two agree (`films_db`, `run_sql`).
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import BREAKEVEN_MULTIPLE, TIER_LABELS

PROJECT = Path(__file__).resolve().parents[1]   # economics-of-cinema/
SQL_DIR = PROJECT / "sql"

# ---------- The decided rules ----------

FLOP_MULTIPLE = 1.0                  # gross below the budget: a flop
HIT_THRESHOLDS = [2.0, BREAKEVEN_MULTIPLE, 3.0]   # the hit line, and the sensitivity either side
PERCENTILES = {"p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90}
MIN_CELL_FILMS = 30                  # a genre x tier cell with fewer films is too thin to read
MIN_GENRE_FILMS = 100                # genres with fewer films are grouped into "Other"
OTHER = "Other"
TINY_GROSS = 1_000                   # a worldwide gross under $1,000 is almost certainly an error
NUMBERS = "the_numbers"
FULL_DOMESTIC = 0.999                # domestic = worldwide: the international gross was not reported
COVID_YEARS = [2020, 2021]           # cinemas closed or restricted: kept, but out of the trend


# ---------- Small reusable helpers ----------

def with_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """budget_tier as an ordered category, so tables run from the cheapest tier to the dearest.

    load_films() already does this; a table read straight from CSV (a test fixture) does not.
    """
    if isinstance(df["budget_tier"].dtype, pd.CategoricalDtype):
        return df
    df = df.copy()
    df["budget_tier"] = pd.Categorical(df["budget_tier"], categories=TIER_LABELS, ordered=True)
    return df


def numbers_only(df: pd.DataFrame) -> pd.DataFrame:
    """Films whose money comes from The Numbers: the robustness check for every result."""
    return df[df["money_source"] == NUMBERS]


def tiny_gross(df: pd.DataFrame) -> pd.DataFrame:
    """Films with a nominal worldwide gross under $1,000: kept in, but flagged."""
    return df[df["worldwide_gross"] < TINY_GROSS]


def hit_label(threshold: float) -> str:
    """2.5 -> 'hit_2.5x': the column name for the hit rate at that multiple."""
    return f"hit_{threshold:.1f}x"


# ---------- Spread of outcomes ----------

def outcome_spread(df: pd.DataFrame, by: str | list[str], column: str = "gross_multiple") -> pd.DataFrame:
    """The 10th, 25th, 50th, 75th and 90th percentiles of `column` for each group.

    `spread` is p75 ÷ p25: how many times the better film of the middle half earned the
    worse one's multiple. 1 would mean every film earned the same; the wider, the bigger
    the gamble. It summarises the percentiles; it is not a new measure of success.
    """
    groups = with_tiers(df).groupby(by, observed=True)[column]
    out = pd.DataFrame({name: groups.quantile(q) for name, q in PERCENTILES.items()})
    out["spread"] = out["p75"] / out["p25"]
    return out


def rates(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Films, hit rate (breakeven_flag) and flop rate (multiple < 1) for each group."""
    df = with_tiers(df).assign(flop=lambda d: d["gross_multiple"] < FLOP_MULTIPLE)
    groups = df.groupby(by, observed=True)
    return pd.DataFrame({
        "films": groups.size(),
        "hit_rate": groups["breakeven_flag"].mean(),
        "flop_rate": groups["flop"].mean(),
    })


# ---------- Act I: does spending more buy success? ----------

def tier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per budget tier: what it costs, what it earns, how often it hits and flops.

    Absolute view: median real_budget and real_gross (2024 dollars).
    Efficiency view: hit rate, flop rate and the spread of gross_multiple.
    """
    df = with_tiers(df)
    groups = df.groupby("budget_tier", observed=True)
    money = pd.DataFrame({
        "median_real_budget": groups["real_budget"].median(),
        "median_real_gross": groups["real_gross"].median(),
    })
    return rates(df, "budget_tier").join(money).join(outcome_spread(df, "budget_tier"))


def hit_rate_sensitivity(df: pd.DataFrame, by: str = "budget_tier",
                         thresholds: list[float] = HIT_THRESHOLDS) -> pd.DataFrame:
    """Share of films reaching each hit line (2.0x, 2.5x, 3.0x) per group, plus 'All films'.

    If the ranking of groups is the same at every line, the result does not hang on 2.5x.
    """
    df = with_tiers(df)
    hits = pd.DataFrame({hit_label(t): df["gross_multiple"] >= t for t in thresholds})
    by_group = hits.groupby(df[by], observed=True).mean()
    overall = hits.mean().to_frame("All films").T
    return pd.concat([by_group, overall])


def rank_correlation(df: pd.DataFrame, x: str = "real_budget",
                     ys: tuple[str, ...] = ("real_gross", "gross_multiple")) -> pd.Series:
    """Spearman rank correlation of `x` with each of `ys`.

    Spearman uses ranks, not values, so the 10,000x outlier counts as just the top rank.
    1 = the bigger x, the bigger y, every time; 0 = no link at all.
    """
    return pd.Series({y: df[x].corr(df[y], method="spearman") for y in ys}, name=f"spearman_vs_{x}")


# ---------- Act II: which bets are riskiest? ----------

def group_rare_genres(df: pd.DataFrame, min_films: int = MIN_GENRE_FILMS) -> pd.DataFrame:
    """Add `genre`: primary_genre, with genres of fewer than `min_films` films grouped as 'Other'.

    Films with no primary_genre are dropped: they cannot be placed in a genre.
    """
    df = df.dropna(subset=["primary_genre"])
    counts = df["primary_genre"].value_counts()
    rare = counts.index[counts < min_films]
    return df.assign(genre=df["primary_genre"].where(~df["primary_genre"].isin(rare), OTHER))


def genre_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """Per genre: films made (popularity) next to median multiple and hit rate (returns).

    The two ranks are kept side by side; `rank_gap` is how far apart they are
    (positive: makes more films than its returns would earn it).
    """
    df = group_rare_genres(df)
    out = rates(df, "genre").join(outcome_spread(df, "genre")[["median"]])
    out = out.rename(columns={"median": "median_multiple"})
    out["popularity_rank"] = out["films"].rank(ascending=False, method="min").astype(int)
    out["returns_rank"] = out["median_multiple"].rank(ascending=False, method="min").astype(int)
    out["rank_gap"] = out["returns_rank"] - out["popularity_rank"]
    return out.sort_values("popularity_rank")


def genre_tier_grid(df: pd.DataFrame, min_films: int = MIN_CELL_FILMS) -> pd.DataFrame:
    """One row per genre x budget tier, every combination present (n = 0 included).

    films, hit_rate, flop_rate, the percentiles of gross_multiple and `spread`, plus
    `enough`: False when the cell has fewer than `min_films` films, so it is greyed out
    and left out of any ranking. Genres run from most films to fewest, 'Other' last.
    """
    df = with_tiers(group_rare_genres(df))
    order = [g for g in df["genre"].value_counts().index if g != OTHER]
    order += [OTHER] if (df["genre"] == OTHER).any() else []
    df["genre"] = pd.Categorical(df["genre"], categories=order, ordered=True)

    cells = pd.MultiIndex.from_product([order, TIER_LABELS], names=["genre", "budget_tier"])
    by = ["genre", "budget_tier"]
    grid = rates(df, by).join(outcome_spread(df, by))
    grid.index = grid.index.set_names(by)
    grid = grid.reindex(cells)
    grid["films"] = grid["films"].fillna(0).astype(int)
    grid["enough"] = grid["films"] >= min_films
    return grid


def riskiest_bets(grid: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The `n` readable cells (enough films) with the highest flop rate."""
    return grid[grid["enough"]].sort_values("flop_rate", ascending=False).head(n)


def best_bets(grid: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """The `n` readable cells with the highest median multiple."""
    return grid[grid["enough"]].sort_values("median", ascending=False).head(n)


# ---------- Act II: where is the money earned? ----------

def domestic_share_films(df: pd.DataFrame) -> pd.DataFrame:
    """Films whose domestic share can be read: money from The Numbers, share known and below 99.9%.

    A share of 100% means The Numbers lists the worldwide gross as equal to the domestic
    gross, i.e. the international gross was not reported (unreported_international()).
    """
    known = df[(df["money_source"] == NUMBERS) & df["domestic_share"].notna()]
    return known[known["domestic_share"] < FULL_DOMESTIC]


def unreported_international(df: pd.DataFrame) -> pd.DataFrame:
    """Films from The Numbers whose worldwide gross equals their domestic gross: left out of the share."""
    return df[(df["money_source"] == NUMBERS) & (df["domestic_share"] >= FULL_DOMESTIC)]


def share_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per group: films, mean share, and the 25th, 50th and 75th percentiles of domestic_share."""
    groups = with_tiers(df).groupby(by, observed=True)["domestic_share"]
    return pd.DataFrame({
        "films": groups.size(),
        "mean_share": groups.mean(),
        "p25": groups.quantile(0.25),
        "median": groups.median(),
        "p75": groups.quantile(0.75),
    })


def share_trend(df: pd.DataFrame, exclude_years: list[int] | None = None) -> pd.Series:
    """How the median domestic share moves with release year, leaving out `exclude_years`.

    spearman: rank correlation of year with the yearly median (-1 = falls every year).
    change_per_decade: slope of a straight line through the yearly medians, x 10 years,
    in share points (-0.06 = six percentage points less domestic per decade).
    """
    df = df[~df["release_year"].isin(exclude_years or [])]
    yearly = df.groupby("release_year")["domestic_share"].median()
    years = pd.Series(yearly.index, index=yearly.index, dtype=float)
    return pd.Series({
        "years": len(yearly),
        "films": len(df),
        "spearman": years.corr(yearly, method="spearman"),
        "change_per_decade": np.polyfit(yearly.index, yearly.to_numpy(), 1)[0] * 10,
    })


def share_split(df: pd.DataFrame) -> pd.DataFrame:
    """Hit rate, flop rate and median multiple for films above and below the median domestic share.

    `side` is "More domestic" (share above the median of `df`) or "More international".
    One row per budget tier and side, plus "All tiers", so budget does not drive the gap.
    """
    df = with_tiers(df)
    median = df["domestic_share"].median()
    df = df.assign(side=np.where(df["domestic_share"] > median, "More domestic", "More international"))
    by_tier = rates(df, ["budget_tier", "side"]).join(
        outcome_spread(df, ["budget_tier", "side"])[["median"]])
    overall = rates(df, "side").join(outcome_spread(df, "side")[["median"]])
    overall.index = pd.MultiIndex.from_product([["All tiers"], overall.index], names=["budget_tier", "side"])
    by_tier.index = by_tier.index.set_names(["budget_tier", "side"])
    out = pd.concat([by_tier, overall]).rename(columns={"median": "median_multiple"})
    out.attrs["median_share"] = median
    return out


# ---------- SQL ----------

def films_db(df: pd.DataFrame) -> sqlite3.Connection:
    """An in-memory SQLite database with one table, `films`, holding `df`.

    budget_tier goes in as text (SQLite has no categories); breakeven_flag as 0/1.
    """
    conn = sqlite3.connect(":memory:")
    table = df.assign(budget_tier=df["budget_tier"].astype(str),
                      breakeven_flag=df["breakeven_flag"].astype(int))
    table.to_sql("films", conn, index=False)
    return conn


def read_sql_file(name: str) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8")


def run_sql(conn: sqlite3.Connection, name: str, params: dict | None = None) -> pd.DataFrame:
    """Run sql/<name> against `conn` and return the result."""
    return pd.read_sql_query(read_sql_file(name), conn, params=params)


def sql_params() -> dict:
    """The rules the SQL files use, from the same constants as the pandas code."""
    return {"flop_multiple": FLOP_MULTIPLE, "min_genre_films": MIN_GENRE_FILMS,
            "hit_low": HIT_THRESHOLDS[0], "hit_high": HIT_THRESHOLDS[-1],
            "full_domestic": FULL_DOMESTIC, "numbers": NUMBERS}


def check_sql_matches(sql: pd.DataFrame, pandas: pd.DataFrame, columns: list[str],
                      tolerance: float = 1e-9) -> int:
    """Raise AssertionError unless SQL and pandas give the same `columns` for the same groups.

    `pandas` is indexed by the group (as rates() returns it); `sql` has the group as
    ordinary columns with the same names. Groups with no films (n = 0 cells of the grid)
    are left out, because SQL returns no row for them. Returns the number of rows compared.
    """
    pandas = pandas[pandas["films"] > 0]
    keys = list(pandas.index.names)
    left = sql.assign(**{k: sql[k].astype(str) for k in keys}).set_index(keys)[columns]
    right = pandas[columns].copy()
    right.index = pd.MultiIndex.from_frame(right.index.to_frame().astype(str)) if len(keys) > 1 \
        else right.index.astype(str)
    if set(left.index) != set(right.index):
        raise AssertionError(f"different groups: only in SQL {set(left.index) - set(right.index)}, "
                             f"only in pandas {set(right.index) - set(left.index)}")
    diff = (left.sort_index().astype(float) - right.sort_index().astype(float)).abs()
    if (diff > tolerance).any().any():
        raise AssertionError(f"SQL and pandas differ:\n{diff[(diff > tolerance).any(axis=1)]}")
    return len(left)
