"""The Epilogue (#28): score the top five films as if they were still pitches.

The five films are not in films_clean (they came out in late 2025 and 2026). Their pitch facts
and results are entered by hand in data/manual/top_five.csv, with a source for each, and are
prepared with the same rules as every film the models learned from (`features.model_table`).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.analysis import OTHER
from src.clean import BASE_YEAR, PROCESSED, PROJECT
from src.features import (
    BOOLEAN,
    CATEGORICAL,
    FEATURES,
    HELD_OUT,
    NUMERIC,
    TARGET,
    UNKNOWN,
    clean_runtime,
    language_group,
    studio_type,
)
from src.models import baseline_pipeline

TOP_FIVE_FILE = PROJECT / "data" / "manual" / "top_five.csv"
SCORES_FILE = PROCESSED / "act4_top_five_scores.csv"
TOP_FIVE_COLUMNS = ["title", "tmdb_id", "release_date", "genre", "runtime", "original_language",
                    "primary_company", "is_franchise", "budget", "worldwide_gross", "checked", "source"]
HIT_LINE = 2.5                                   # the hit line used throughout: gross >= 2.5x budget
PUSHES = 3                                       # the biggest pushes up or down shown per film


def load_top_five(path: Path = TOP_FIVE_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["release_date"])
    missing = sorted(set(TOP_FIVE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return df


def real_money(amount: pd.Series, year: pd.Series, cpi: pd.Series,
               base_year: int = BASE_YEAR) -> pd.Series:
    """Restate money in base_year dollars with the annual average CPI (as in `clean`)."""
    if not year.isin(cpi.index).all():
        raise ValueError(f"CPI has no value for {sorted(set(year) - set(cpi.index))}")
    return amount * cpi[base_year] / year.map(cpi)


def pitch_table(films: pd.DataFrame, cpi: pd.Series, known_genres: set[str]) -> pd.DataFrame:
    """The hand-entered films as model rows: the same features, built the same way.

    A genre the models never saw as its own group becomes "Other", as rare genres were in training.
    """
    year = films["release_date"].dt.year
    runtime = clean_runtime(films["runtime"].astype(float))
    genre = films["genre"].fillna(UNKNOWN)
    out = pd.DataFrame({
        "tmdb_id": films["tmdb_id"],
        "title": films["title"],
        "release_year": year,
        "log_real_budget": np.log10(real_money(films["budget"], year, cpi)),
        "runtime": runtime,
        "genre": genre.where(genre.isin(known_genres), OTHER),
        "release_month": films["release_date"].dt.month,
        "studio_type": films["primary_company"].map(studio_type),
        "language": films["original_language"].map(language_group),
        "is_franchise": films["is_franchise"].astype(bool),
        "runtime_missing": runtime.isna(),
    })
    return out


def outcomes(films: pd.DataFrame) -> pd.DataFrame:
    """What happened: worldwide gross over budget, and whether that clears the hit line."""
    multiple = films["worldwide_gross"] / films["budget"]
    return pd.DataFrame({"title": films["title"], "actual_multiple": multiple,
                         "actual_hit": multiple >= HIT_LINE, "checked": films["checked"]})


# ---------- The model a studio would use ----------

def history(table: pd.DataFrame, held_out: list[int] = HELD_OUT) -> pd.DataFrame:
    """Every film the final model learns from: all years except the COVID years."""
    return table[~table["release_year"].isin(held_out)]


def final_model(table: pd.DataFrame, c: float) -> Pipeline:
    """The logistic regression, refit on all non-COVID years with the C tuned in Act III."""
    past = history(table)
    return baseline_pipeline(c).fit(past[FEATURES], past[TARGET])


def score_pitches(models: dict[str, Pipeline], pitches: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Each film's predicted chance of a hit from each model, and whether it clears `threshold`."""
    out = pitches[["title"]].copy()
    for label, model in models.items():
        out[label] = model.predict_proba(pitches[FEATURES])[:, 1]
    first = next(iter(models))
    out["called_hit"] = out[first] >= threshold
    return out


def pushes(model: Pipeline, pitches: pd.DataFrame) -> pd.DataFrame:
    """How much each feature moves each film's odds of a hit, as an odds multiplier.

    Compared with a typical film: the reference categories (an independent English-language
    drama out in September, not a franchise film) at the training average budget and runtime.
    The multipliers of one film, times the typical film's odds, give that film's odds.
    Rows: films; columns: features.
    """
    prepare, logit = model.named_steps["prepare"], model.named_steps["model"]
    x = prepare.transform(pitches[FEATURES])
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    names = prepare.get_feature_names_out()
    owner = [n if n in NUMERIC + BOOLEAN else next(c for c in CATEGORICAL if n.startswith(f"{c}_"))
             for n in names]
    parts = pd.DataFrame(x * logit.coef_[0], columns=names, index=pitches["title"])
    return np.exp(parts.T.groupby(owner).sum().T)[FEATURES]


def top_pushes(multipliers: pd.DataFrame, labels: dict[str, str], n: int = PUSHES) -> pd.Series:
    """For each film, its `n` largest pushes in plain words, e.g. 'Franchise film x2.6'."""
    def words(row: pd.Series) -> str:
        biggest = np.log(row).abs().sort_values(ascending=False).index[:n]
        return ", ".join(f"{labels.get(f, f)} x{row[f]:.2f}" for f in biggest)
    return multipliers.apply(words, axis=1)


SCORECARD_COLUMNS = ["title", "budget", "chance_logistic", "chance_boosting", "called_hit",
                     "worldwide_gross", "actual_multiple", "actual_hit", "why"]


def scorecard(films: pd.DataFrame, scores: pd.DataFrame, multipliers: pd.DataFrame,
              labels: dict[str, str]) -> pd.DataFrame:
    """One row per film: predicted chances (from `score_pitches`) against what happened.

    `films` is top_five.csv, `multipliers` the output of `pushes`; `why` names each film's
    biggest pushes with `labels`.
    """
    out = scores.merge(outcomes(films), on="title").merge(
        films[["title", "budget", "worldwide_gross"]], on="title")
    why = top_pushes(multipliers, labels)
    out["why"] = out["title"].map(why)
    return out[SCORECARD_COLUMNS]


def typical_chance(model: Pipeline) -> float:
    """The predicted chance of a hit for the typical film `pushes` compares with."""
    return float(1 / (1 + np.exp(-model.named_steps["model"].intercept_[0])))
