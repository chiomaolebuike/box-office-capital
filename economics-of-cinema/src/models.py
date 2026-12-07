"""Act III models: the logistic regression baseline (#26) and gradient boosting (#27).

Everything here is fit on the training years only (see `features.time_split`). Tuning uses
folds by year inside the training years, so the test years are scored once, at the end.
Notebook 03 runs the models and writes their summaries for the dashboard.
"""

from collections.abc import Callable
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.clean import PROCESSED
from src.features import BOOLEAN, CATEGORICAL, FEATURES, NUMERIC, TARGET

# Each category is compared with the most common value in the data, so an odds ratio
# reads "compared with a typical film": an independent English-language drama out in September.
REFERENCE = {"genre": "Drama", "release_month": 9, "studio_type": "Independent", "language": "en"}

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]   # regularisation strengths tried (smaller = stronger)
FOLD_YEARS = 3                               # each tuning fold tests on 3 consecutive years
N_FOLDS = 4                                  # with 2000-2017: test 2006-08, 2009-11, 2012-14, 2015-17
RUNTIME_STEP = 10                            # runtime odds ratios are per 10 minutes
DEFAULT_THRESHOLD = 0.5

# Gradient boosting (#27): a small grid, tuned on the same year folds. 24 settings.
BOOSTING_GRID = {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15, 31],
                 "max_iter": [100, 300], "min_samples_leaf": [20, 80]}
BOOTSTRAP_SAMPLES = 1000
IMPORTANCE_REPEATS = 20
SEED = 0

METRICS_FILE = PROCESSED / "act3_baseline_metrics.csv"
COEFFICIENTS_FILE = PROCESSED / "act3_baseline_coefficients.csv"
COMPARISON_FILE = PROCESSED / "act3_model_comparison.csv"
IMPORTANCE_FILE = PROCESSED / "act3_feature_importance.csv"


# ---------- The pipeline ----------

def baseline_pipeline(c: float = 1.0) -> Pipeline:
    """Scale the numeric features, one-hot the categories, then a logistic regression.

    Missing runtimes are filled with the training median (the `runtime_missing` flag keeps
    the fact that they were missing). A category never seen in training is treated as the
    reference value.
    """
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("category", OneHotEncoder(drop=[REFERENCE[c] for c in CATEGORICAL],
                                   handle_unknown="ignore"), CATEGORICAL),
        ("flag", FunctionTransformer(lambda x: x.astype(int), feature_names_out="one-to-one"),
         BOOLEAN),
    ], verbose_feature_names_out=False)
    return Pipeline([("prepare", prepare), ("model", LogisticRegression(C=c, max_iter=2000))])


# ---------- Tuning with folds by year ----------

def year_folds(years: pd.Series, n_folds: int = N_FOLDS,
               fold_years: int = FOLD_YEARS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds: each trains on every year before its test block.

    Returns (train positions, test positions) pairs, oldest test block first.
    """
    unique = sorted(years.unique())
    if len(unique) <= n_folds * fold_years:
        raise ValueError(f"need more than {n_folds * fold_years} years to make {n_folds} folds")
    values = years.to_numpy()
    folds = []
    for k in range(n_folds, 0, -1):
        block = unique[len(unique) - k * fold_years: len(unique) - (k - 1) * fold_years]
        folds.append((np.flatnonzero(values < block[0]), np.flatnonzero(np.isin(values, block))))
    return folds


def fold_aucs(train: pd.DataFrame, make: Callable[[], Pipeline]) -> dict[str, float]:
    """ROC AUC of a fresh model from `make` on each year fold of `train`, with the mean."""
    folds = year_folds(train["release_year"])
    aucs = []
    for fit_rows, score_rows in folds:
        fit, held = train.iloc[fit_rows], train.iloc[score_rows]
        model = make().fit(fit[FEATURES], fit[TARGET])
        aucs.append(roc_auc_score(held[TARGET], model.predict_proba(held[FEATURES])[:, 1]))
    return dict(zip(_fold_names(train, folds), aucs)) | {"mean_auc": float(np.mean(aucs))}


def tune_c(train: pd.DataFrame, grid: list[float] = C_GRID) -> pd.DataFrame:
    """ROC AUC of each C on each year fold, with the mean. Rows: C; best C first."""
    rows = {c: fold_aucs(train, lambda c=c: baseline_pipeline(c)) for c in grid}
    return pd.DataFrame(rows).T.rename_axis("C").sort_values("mean_auc", ascending=False)


def _fold_names(train: pd.DataFrame, folds) -> list[str]:
    years = train["release_year"].to_numpy()
    return [f"auc_{years[s].min()}-{years[s].max()}" for _, s in folds]


def fit_baseline(train: pd.DataFrame, c: float) -> Pipeline:
    return baseline_pipeline(c).fit(train[FEATURES], train[TARGET])


# ---------- Gradient boosting ----------

def boosting_pipeline(**params) -> Pipeline:
    """Gradient-boosted trees on the same features, with categories handled natively.

    The categories are numbered (a category never seen in training becomes missing), and
    the trees split on them as groups, not as ordered numbers. Missing runtimes are left
    missing: the trees learn where to send them. Early stopping is off, because it would
    hold out random films rather than later years; the number of trees is tuned instead.
    """
    prepare = ColumnTransformer([
        ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
         CATEGORICAL),
        ("rest", "passthrough", NUMERIC + BOOLEAN),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    model = HistGradientBoostingClassifier(categorical_features=CATEGORICAL, early_stopping=False,
                                           random_state=SEED, **params)
    return Pipeline([("prepare", prepare), ("model", model)])


def tune_boosting(train: pd.DataFrame, grid: dict[str, list] = BOOSTING_GRID) -> pd.DataFrame:
    """ROC AUC of every combination in `grid` on each year fold. Best first."""
    rows = []
    for values in product(*grid.values()):
        params = dict(zip(grid, values))
        rows.append(params | fold_aucs(train, lambda p=params: boosting_pipeline(**p)))
    return pd.DataFrame(rows).sort_values("mean_auc", ascending=False, ignore_index=True)


def best_params(tuning: pd.DataFrame, grid: dict[str, list] = BOOSTING_GRID) -> dict:
    """The settings in the top row of `tune_boosting`, as plain Python values."""
    top = tuning.iloc[0]
    return {k: type(grid[k][0])(top[k]) for k in grid}


def majority_model(train: pd.DataFrame) -> DummyClassifier:
    """Always says "flop" (the larger class): the floor every model must clear."""
    return DummyClassifier(strategy="most_frequent").fit(train[FEATURES], train[TARGET])


# ---------- Scoring ----------

def score(model: Pipeline, part: pd.DataFrame, threshold: float) -> dict:
    """ROC AUC, precision and recall of a model on one set, calling a hit above `threshold`."""
    p = model.predict_proba(part[FEATURES])[:, 1]
    called = p >= threshold
    y = part[TARGET].to_numpy()
    return {"films": len(part), "hit_rate": y.mean(), "roc_auc": roc_auc_score(y, p),
            "threshold": threshold, "called_hits": int(called.sum()),
            "precision": precision_score(y, called, zero_division=0),
            "recall": recall_score(y, called, zero_division=0),
            "accuracy": accuracy_score(y, called)}


def metrics_table(model: Pipeline, splits: dict[str, pd.DataFrame],
                  thresholds: dict[str, float]) -> pd.DataFrame:
    """One row per (set, threshold rule): the scores of `score`."""
    rows = [{"set": name, "rule": rule} | score(model, part, t)
            for rule, t in thresholds.items() for name, part in splits.items()]
    return pd.DataFrame(rows)


def compare_models(models: dict[str, Pipeline], sets: dict[str, pd.DataFrame],
                   threshold: float) -> pd.DataFrame:
    """One row per (set, model): the scores of `score` at one shared threshold."""
    rows = [{"set": name, "model": label} | score(model, part, threshold)
            for name, part in sets.items() for label, model in models.items()]
    return pd.DataFrame(rows)


def bootstrap_auc_gap(model_a, model_b, part: pd.DataFrame, samples: int = BOOTSTRAP_SAMPLES,
                      seed: int = SEED) -> dict:
    """How sure is the ROC AUC gap (b minus a) on `part`? Resample its films with replacement.

    Both models are scored on the same resampled films each time (a paired bootstrap).
    Returns the gap on all films, the middle 95% of the resampled gaps, and the share of
    resamples in which b did better.
    """
    y = part[TARGET].to_numpy()
    pa = model_a.predict_proba(part[FEATURES])[:, 1]
    pb = model_b.predict_proba(part[FEATURES])[:, 1]
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(samples):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():                 # one class only: AUC undefined
            continue
        gaps.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    gaps = np.array(gaps)
    return {"gap": roc_auc_score(y, pb) - roc_auc_score(y, pa),
            "low": float(np.percentile(gaps, 2.5)), "high": float(np.percentile(gaps, 97.5)),
            "share_b_better": float((gaps > 0).mean())}


# ---------- What the models lean on ----------

def importance_table(models: dict[str, Pipeline], part: pd.DataFrame,
                     repeats: int = IMPORTANCE_REPEATS, seed: int = SEED) -> pd.DataFrame:
    """Permutation importance: how far ROC AUC falls when one feature is shuffled.

    Works on the raw features, so a category counts once, however many columns it becomes.
    One row per (model, feature), largest drop first within each model.
    """
    rows = []
    for label, model in models.items():
        r = permutation_importance(model, part[FEATURES], part[TARGET], scoring="roc_auc",
                                   n_repeats=repeats, random_state=seed)
        rows += [{"model": label, "feature": f, "auc_drop": m, "sd": sd}
                 for f, m, sd in zip(FEATURES, r.importances_mean, r.importances_std)]
    out = pd.DataFrame(rows)
    return out.sort_values(["model", "auc_drop"], ascending=[True, False], ignore_index=True)


def importance_wide(importance: pd.DataFrame, models: list[str],
                    labels: dict[str, str] | None = None) -> pd.DataFrame:
    """`importance_table` as one row per feature and one column per model (in `models` order).

    Sorted by the last model's fall in ROC AUC, largest first; features renamed with `labels`.
    """
    wide = importance.pivot(index="feature", columns="model", values="auc_drop")[models]
    wide = wide.sort_values(models[-1], ascending=False)
    wide.index = wide.index.map(lambda f: (labels or {}).get(f, f))
    return wide.rename_axis(None).rename_axis(None, axis=1)


def budget_response(models: dict[str, Pipeline], part: pd.DataFrame,
                    budgets: list[float]) -> pd.DataFrame:
    """Average predicted hit chance if every film in `part` had each real budget (in dollars).

    Everything else about each film stays as it is, so this shows the shape of what each
    model learned about budget (a partial dependence). Rows: budgets; columns: models.
    """
    out = {}
    for label, model in models.items():
        x = part[FEATURES].copy()
        means = []
        for b in budgets:
            x["log_real_budget"] = np.log10(b)
            means.append(model.predict_proba(x)[:, 1].mean())
        out[label] = means
    return pd.DataFrame(out, index=pd.Index(budgets, name="real_budget"))


# ---------- Reading the coefficients ----------

def odds_ratios(model: Pipeline) -> pd.DataFrame:
    """Each coefficient as an odds ratio, in units a reader can use.

    Budget is per tenfold rise in real budget (it is a base-10 log), runtime per 10 minutes,
    a category compared with its reference value, a flag compared with the flag being off.
    """
    prepare, logit = model.named_steps["prepare"], model.named_steps["model"]
    names = prepare.get_feature_names_out()
    coef = pd.Series(logit.coef_[0], index=names)
    scale = pd.Series(prepare.named_transformers_["numeric"][-1].scale_, index=NUMERIC)
    per_unit = {"log_real_budget": 1.0, "runtime": RUNTIME_STEP}
    unit = {"log_real_budget": "10x the real budget", "runtime": f"{RUNTIME_STEP} more minutes"}

    rows = []
    for name, b in coef.items():
        if name in NUMERIC:
            b = b / scale[name] * per_unit[name]          # undo the scaling
            feature, value, compared = name, unit[name], "per step"
        elif name in BOOLEAN:
            feature, value, compared = name, "yes", "no"
        else:
            feature = next(c for c in CATEGORICAL if name.startswith(f"{c}_"))
            value, compared = name.removeprefix(f"{feature}_"), str(REFERENCE[feature])
        rows.append({"feature": feature, "value": value, "compared_with": compared,
                     "coefficient": b, "odds_ratio": np.exp(b)})
    out = pd.DataFrame(rows)
    return out.sort_values("coefficient", key=abs, ascending=False, ignore_index=True)


# ---------- The whole baseline, end to end ----------

def run_baseline(table: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> dict:
    """Tune C on the training years, refit on all of them, score every set at both thresholds."""
    train = splits["train"]
    tuning = tune_c(train)
    best_c = float(tuning.index[0])
    model = fit_baseline(train, best_c)
    thresholds = {"training hit rate": float(train[TARGET].mean()),
                  "0.5": DEFAULT_THRESHOLD}
    return {"tuning": tuning, "c": best_c, "model": model, "thresholds": thresholds,
            "metrics": metrics_table(model, splits, thresholds), "odds": odds_ratios(model)}

