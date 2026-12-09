"""features.py: the pre-release modelling table for Act III (#24).

    from src.features import model_table, FEATURES, TARGET
    from src.clean import load_films
    table = model_table(load_films(), pd.read_csv("data/processed/franchise_flags.csv"))

The model may only use what a greenlight committee knows before release: the budget, the
genre, the planned release month and runtime, who is making it, its language, and whether
it continues an earlier film. Everything measured after release is left out, and why is
written down in EXCLUDED. The 2026 "top five" films are scored in the Epilogue as pitches,
so they must never be in the modelling data (check_no_top_five).
"""

import re

import numpy as np
import pandas as pd

from src.analysis import COVID_YEARS, MIN_GENRE_FILMS, OTHER, TINY_GROSS

# ---------- The decided rules ----------

TARGET = "breakeven_flag"                       # gross multiple >= 2.5
ID_COLUMNS = ["tmdb_id", "title", "release_year"]   # kept to split and look up films; never features

NUMERIC = ["log_real_budget", "runtime"]
CATEGORICAL = ["genre", "release_month", "studio_type", "language"]
BOOLEAN = ["is_franchise", "runtime_missing"]
FEATURES = NUMERIC + CATEGORICAL + BOOLEAN

# How the features are named in charts and tables meant for readers.
FEATURE_LABELS = {"log_real_budget": "Budget", "runtime": "Runtime", "genre": "Genre",
                  "release_month": "Release month", "studio_type": "Studio type",
                  "language": "Language", "is_franchise": "Franchise film",
                  "runtime_missing": "Runtime missing"}

# Every column of films_clean (or the raw TMDB file) that is not a feature, and why.
EXCLUDED = {
    "popularity": "TMDB popularity is measured after release, driven by the film's success",
    "vote_count": "votes are cast after release: more votes means more people saw it",
    "vote_average": "ratings are given after release by people who saw the film",
    "worldwide_gross": "the outcome itself",
    "domestic_gross": "the outcome itself",
    "real_gross": "the outcome itself",
    "gross_multiple": "the outcome itself: the target is this multiple >= 2.5",
    "domestic_share": "built from the grosses, so known only after release",
    "budget": "replaced by log_real_budget (2024 dollars, so years are comparable)",
    "real_budget": "used as log_real_budget: the model sees the logarithm",
    "budget_tier": "a cruder copy of the budget",
    "money_source": "how the data was collected, not a fact about the film",
    "matched": "how the data was collected, not a fact about the film",
    "primary_company": "used as studio_type: 3,580 companies are too many to learn from",
    "primary_genre": "used as genre, with rare genres grouped",
    "original_language": "used as language, with rare languages grouped",
}

RUNTIME_RANGE = (40, 300)          # minutes: outside this a runtime is unknown (0) or an error
LANGUAGES = ["en", "hi", "fr", "ru", "es", "zh"]   # 85% of films; the rest are "other"
UNKNOWN = "Unknown"

# Studio type, from the first production company (not the distributor).
#   Major: the six big studio groups of 2000-2024 and their labels.
#   Mini-major: large studios outside them, in the US or abroad.
#   Independent: everything else.  Unknown: no company listed.
MAJOR = "Major"
MINI_MAJOR = "Mini-major"
INDEPENDENT = "Independent"
STUDIO_PATTERNS = {
    MAJOR: [
        # Disney (with Pixar, Marvel, Lucasfilm and, from 2019, 20th Century)
        r"(the )?walt disney", r"disney(toon| television animation|nature| world cinema)",
        r"pixar", r"marvel (studios|enterprises|entertainment)", r"lucasfilm",
        r"touchstone pictures", r"hollywood pictures", r"buena vista pictures",
        r"20th century (studios|fox)", r"twentieth century fox",
        r"fox (2000|atomic|searchlight)", r"fox (international|television) ", r"searchlight pictures",
        # Warner Bros. Discovery
        r"warner (bros|independent)", r"new line cinema", r"castle rock entertainment",
        r"dc (comics|entertainment|films)", r"hbo( films)?", r"turner pictures",
        # Comcast / Universal
        r"universal (pictures|1440|cinema)", r"focus features", r"illumination", r"working title films",
        r"dreamworks animation",
        # Paramount
        r"paramount", r"nickelodeon movies", r"mtv films",
        # Sony
        r"columbia (pictures|tristar)", r"sony pictures", r"tristar pictures", r"screen gems",
        r"stage 6 films",
    ],
    MINI_MAJOR: [
        r"lionsgate", r"lions gate", r"summit entertainment", r"metro-goldwyn-mayer", r"united artists",
        r"orion pictures", r"dreamworks pictures", r"legendary (pictures|east)", r"miramax",
        r"dimension films", r"the weinstein company", r"stx films", r"relativity media",
        r"(new )?regency (enterprises|pictures|productions)", r"village roadshow pictures",
        r"lakeshore entertainment", r"revolution studios", r"open road films", r"annapurna pictures",
        r"a24", r"blumhouse productions", r"amblin entertainment", r"entertainment one", r"skydance",
        r"spyglass entertainment", r"participant", r"tsg entertainment", r"dune entertainment",
        r"ratpac entertainment", r"amazon( mgm)? studios", r"apple studios", r"netflix",
        r"studiocanal", r"europacorp", r"gaumont", r"path[eé]", r"yash raj films", r"t-series",
        r"toho", r"cj entertainment", r"bona film group", r"huayi brothers", r"wanda (films|pictures)",
        r"alibaba pictures",
    ],
}
_STUDIO_RES = {kind: re.compile(r"^(" + "|".join(p) + r")\b", re.IGNORECASE)
               for kind, p in STUDIO_PATTERNS.items()}

# The Epilogue's films: scored as pitches, never trained or tested on. Matched on title
# for films released from TOP_FIVE_FROM on, so an older namesake (The Odyssey, 2016) is kept.
TOP_FIVE = ["The Odyssey", "Spider-Man: Brand New Day", "Project Hail Mary", "Marty Supreme", "Obsession"]
TOP_FIVE_FROM = 2025

# The train/test split (#25), by release year, never at random: the model learns from the
# past and is tested on later films, as a studio would use it. 2020-21 (COVID) are in
# neither set; they are scored separately as a stress test.
TRAIN_LAST = 2017
HELD_OUT = COVID_YEARS                                    # [2020, 2021]
SPLITS = ["train", "test", "covid"]


# ---------- One column at a time ----------

def studio_type(company) -> str:
    """'Major', 'Mini-major', 'Independent', or 'Unknown' (no company) for a production company."""
    if not isinstance(company, str) or not company.strip():
        return UNKNOWN
    for kind, pattern in _STUDIO_RES.items():
        if pattern.match(company.strip()):
            return kind
    return INDEPENDENT


def language_group(code) -> str:
    """The ISO language code if it is one of LANGUAGES, else 'other' ('Unknown' if missing)."""
    if not isinstance(code, str) or not code:
        return UNKNOWN
    return code if code in LANGUAGES else "other"


def clean_runtime(runtime: pd.Series) -> pd.Series:
    """Runtime in minutes, missing where it is 0 (unknown) or outside RUNTIME_RANGE (an error)."""
    low, high = RUNTIME_RANGE
    return runtime.where(runtime.between(low, high)).astype(float)


def genre_group(genre: pd.Series, min_films: int = MIN_GENRE_FILMS) -> pd.Series:
    """primary_genre with genres under `min_films` films grouped as 'Other', and missing as 'Unknown'."""
    counts = genre.value_counts()
    rare = counts[counts < min_films].index
    return genre.where(~genre.isin(rare), OTHER).fillna(UNKNOWN)


# ---------- The table ----------

def check_no_top_five(df: pd.DataFrame) -> None:
    """Fail if any of the Epilogue's films (same title, released from TOP_FIVE_FROM on) is in `df`."""
    recent = df[df["release_year"] >= TOP_FIVE_FROM]
    titles = set(recent["title"].str.strip().str.casefold())
    found = [t for t in TOP_FIVE if t.casefold() in titles]
    if found:
        raise ValueError(f"The Epilogue's films must not be in the modelling data: {found}")


def check_no_leakage(table: pd.DataFrame) -> None:
    """Fail if a column measured after release (or another excluded column) is among the features."""
    leaked = sorted(set(FEATURES) & set(EXCLUDED))
    extra = sorted(set(table.columns) - set(ID_COLUMNS) - set(FEATURES) - {TARGET})
    if leaked or extra:
        raise ValueError(f"Not allowed in the modelling table: excluded {leaked}, unexpected {extra}")


def model_table(films: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """One row per film: ID_COLUMNS, FEATURES and TARGET, ready for a train/test split.

    `films` is films_clean; `flags` is franchise_flags.csv. Films with a worldwide gross
    under TINY_GROSS are dropped: their outcome is almost certainly a data error.
    """
    films = films[films["worldwide_gross"] >= TINY_GROSS]
    check_no_top_five(films)
    flags = flags.set_index("tmdb_id")["is_franchise"]
    if not films["tmdb_id"].isin(flags.index).all():
        raise ValueError("Some films have no franchise flag: rerun python -m src.franchise")
    runtime = clean_runtime(films["runtime"])
    table = pd.DataFrame({
        "tmdb_id": films["tmdb_id"],
        "title": films["title"],
        "release_year": films["release_year"],
        "log_real_budget": np.log10(films["real_budget"]),
        "runtime": runtime,
        "genre": genre_group(films["primary_genre"]),
        "release_month": films["release_month"].astype(int),
        "studio_type": films["primary_company"].map(studio_type),
        "language": films["original_language"].map(language_group),
        "is_franchise": films["tmdb_id"].map(flags).astype(bool),
        "runtime_missing": runtime.isna(),
        TARGET: films[TARGET].astype(bool),
    }).reset_index(drop=True)
    check_no_leakage(table)
    return table


def feature_summary(table: pd.DataFrame) -> pd.DataFrame:
    """One row per feature: its kind, missing values, distinct values, and the hit rate it ranges over.

    lowest_hit_rate and highest_hit_rate are the extremes of the hit rate across the feature's
    groups (numeric features in quartiles): a first, one-feature-at-a-time look at how much
    it may matter.
    """
    rows = []
    for name in FEATURES:
        col = table[name]
        groups = pd.qcut(col, 4, duplicates="drop") if name in NUMERIC else col
        rate = table[TARGET].groupby(groups, observed=True).mean()
        kind = "numeric" if name in NUMERIC else "categorical" if name in CATEGORICAL else "yes/no"
        rows.append({"feature": name, "kind": kind, "missing": col.isna().mean(),
                     "distinct": col.nunique(), "lowest_hit_rate": rate.min(),
                     "highest_hit_rate": rate.max()})
    return pd.DataFrame(rows).set_index("feature")


# ---------- The train/test split ----------

def time_split(table: pd.DataFrame, train_last: int = TRAIN_LAST,
               held_out: list[int] = HELD_OUT) -> dict[str, pd.DataFrame]:
    """Split the modelling table by release year: train up to `train_last`, test after it.

    Years in `held_out` go to a separate "covid" set. Every film lands in exactly one set.
    """
    year = table["release_year"]
    covid = year.isin(held_out)
    out = {"train": table[(year <= train_last) & ~covid],
           "test": table[(year > train_last) & ~covid],
           "covid": table[covid]}
    if sum(len(part) for part in out.values()) != len(table):
        raise ValueError("time_split lost or repeated films")
    return out


def split_balance(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per set: its years, films, hits and hit rate (the class balance)."""
    rows = {}
    for name, part in splits.items():
        years = sorted(part["release_year"].unique())
        rows[name] = {"years": ", ".join(_year_ranges(years)), "films": len(part),
                      "hits": int(part[TARGET].sum()), "hit_rate": part[TARGET].mean()}
    return pd.DataFrame(rows).T.astype({"films": int, "hits": int, "hit_rate": float})


def _year_ranges(years: list[int]) -> list[str]:
    """[2018, 2019, 2022, 2023, 2024] -> ['2018-2019', '2022-2024']."""
    ranges, start = [], None
    for i, y in enumerate(years):
        start = y if start is None else start
        if i == len(years) - 1 or years[i + 1] != y + 1:
            ranges.append(str(y) if start == y else f"{start}-{y}")
            start = None
    return ranges


# ---------- Looking at the table ----------

def hit_rate_by(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Films and hit rate for each value of `column`."""
    return table.groupby(column)[TARGET].agg(films="size", hit_rate="mean")


def money_source(part: pd.DataFrame, films: pd.DataFrame) -> pd.Series:
    """Where each film's budget and gross come from ("the_numbers" or "tmdb"), from films_clean.

    The modelling table leaves `money_source` out (it is not a pitch fact); this looks it up
    by tmdb_id. Aligned with `part`'s rows.
    """
    source = films.set_index("tmdb_id")["money_source"]
    return pd.Series(source.loc[part["tmdb_id"]].to_numpy(), index=part.index, name="money_source")


def money_source_share(splits: dict[str, pd.DataFrame], films: pd.DataFrame) -> pd.DataFrame:
    """Share of each set's films by money source. Rows: sources; columns: sets."""
    return pd.DataFrame({name: money_source(part, films).value_counts(normalize=True)
                         for name, part in splits.items()})


def split_by_money_source(part: pd.DataFrame, films: pd.DataFrame,
                          name: str) -> dict[str, pd.DataFrame]:
    """`part` cut in two by money source, named "<name>, money from The Numbers" and "... TMDB"."""
    numbers = money_source(part, films) == "the_numbers"
    return {f"{name}, money from The Numbers": part[numbers],
            f"{name}, money from TMDB": part[~numbers]}

