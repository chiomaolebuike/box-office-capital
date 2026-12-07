"""Act III models: the logistic regression baseline (#26).

Everything here is fit on the training years only (see `features.time_split`). Tuning uses
folds by year inside the training years, so the test years are scored once, at the end.
Notebook 03 runs the baseline and writes its summaries for the dashboard.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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

METRICS_FILE = PROCESSED / "act3_baseline_metrics.csv"
COEFFICIENTS_FILE = PROCESSED / "act3_baseline_coefficients.csv"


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


def tune_c(train: pd.DataFrame, grid: list[float] = C_GRID) -> pd.DataFrame:
    """ROC AUC of each C on each year fold, with the mean. Rows: C; best C first."""
    folds = year_folds(train["release_year"])
    rows = {}
    for c in grid:
        aucs = []
        for fit_rows, score_rows in folds:
            fit, score = train.iloc[fit_rows], train.iloc[score_rows]
            model = baseline_pipeline(c).fit(fit[FEATURES], fit[TARGET])
            aucs.append(roc_auc_score(score[TARGET], model.predict_proba(score[FEATURES])[:, 1]))
        rows[c] = dict(zip(_fold_names(train, folds), aucs)) | {"mean_auc": np.mean(aucs)}
    return pd.DataFrame(rows).T.rename_axis("C").sort_values("mean_auc", ascending=False)


def _fold_names(train: pd.DataFrame, folds) -> list[str]:
    years = train["release_year"].to_numpy()
    return [f"auc_{years[s].min()}-{years[s].max()}" for _, s in folds]


def fit_baseline(train: pd.DataFrame, c: float) -> Pipeline:
    return baseline_pipeline(c).fit(train[FEATURES], train[TARGET])


# ---------- Scoring ----------

def score(model: Pipeline, part: pd.DataFrame, threshold: float) -> dict:
    """ROC AUC, precision and recall of a model on one set, calling a hit above `threshold`."""
    p = model.predict_proba(part[FEATURES])[:, 1]
    called = p >= threshold
    y = part[TARGET].to_numpy()
    return {"films": len(part), "hit_rate": y.mean(), "roc_auc": roc_auc_score(y, p),
            "threshold": threshold, "called_hits": int(called.sum()),
            "precision": precision_score(y, called, zero_division=0),
            "recall": recall_score(y, called, zero_division=0)}


def metrics_table(model: Pipeline, splits: dict[str, pd.DataFrame],
                  thresholds: dict[str, float]) -> pd.DataFrame:
    """One row per (set, threshold rule): the scores of `score`."""
    rows = [{"set": name, "rule": rule} | score(model, part, t)
            for rule, t in thresholds.items() for name, part in splits.items()]
    return pd.DataFrame(rows)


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

