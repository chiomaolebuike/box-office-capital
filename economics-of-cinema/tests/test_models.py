import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES, TARGET, time_split
from src.models import (
    REFERENCE,
    baseline_pipeline,
    metrics_table,
    odds_ratios,
    run_baseline,
    score,
    tune_c,
    year_folds,
)


@pytest.fixture
def table() -> pd.DataFrame:
    """A small made-up modelling table, 2000-2024, where franchise films hit more often."""
    rng = np.random.default_rng(0)
    n = 1500
    franchise = rng.random(n) < 0.3
    t = pd.DataFrame({
        "tmdb_id": range(n),
        "title": [f"film {i}" for i in range(n)],
        "release_year": rng.integers(2000, 2025, n),
        "log_real_budget": rng.normal(7, 0.5, n),
        "runtime": np.where(rng.random(n) < 0.05, np.nan, rng.normal(105, 15, n)),
        "genre": rng.choice(["Drama", "Comedy", "Action"], n),
        "release_month": rng.integers(1, 13, n),
        "studio_type": rng.choice(["Independent", "Major", "Mini-major", "Unknown"], n),
        "language": rng.choice(["en", "fr", "other"], n),
        "is_franchise": franchise,
    })
    t["runtime_missing"] = t["runtime"].isna()
    t[TARGET] = rng.random(n) < np.where(franchise, 0.6, 0.25)
    return t


def test_pipeline_fits_and_handles_a_category_never_seen_in_training(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    new = table.head(3).copy()
    new["genre"] = "Western"                       # never in the training data
    with pytest.warns(UserWarning):                # sklearn notes it is treated as the reference
        p = model.predict_proba(new[FEATURES])[:, 1]
    assert ((p > 0) & (p < 1)).all()


def test_year_folds_never_train_on_a_later_year_than_they_test():
    years = pd.Series(list(range(2000, 2018)) * 2)
    folds = year_folds(years)
    assert len(folds) == 4
    for fit, test in folds:
        assert years.iloc[fit].max() < years.iloc[test].min()
    assert sorted(years.iloc[folds[-1][1]].unique()) == [2015, 2016, 2017]
    assert sorted(years.iloc[folds[0][1]].unique()) == [2006, 2007, 2008]


def test_year_folds_need_enough_years():
    with pytest.raises(ValueError, match="more than 12 years"):
        year_folds(pd.Series(range(2000, 2012)))


def test_tune_c_reports_each_fold_and_puts_the_best_c_first(table):
    tuning = tune_c(time_split(table)["train"], grid=[0.1, 1.0])
    assert list(tuning.columns) == ["auc_2006-2008", "auc_2009-2011", "auc_2012-2014",
                                    "auc_2015-2017", "mean_auc"]
    assert tuning["mean_auc"].is_monotonic_decreasing


def test_score_calls_hits_above_the_threshold(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    everything = score(model, table, threshold=0.0)    # every film called a hit
    assert everything["called_hits"] == len(table) and everything["recall"] == 1.0
    assert everything["precision"] == pytest.approx(table[TARGET].mean())
    nothing = score(model, table, threshold=1.01)
    assert nothing["called_hits"] == 0 and nothing["recall"] == 0.0


def test_metrics_table_has_a_row_per_set_and_rule(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    m = metrics_table(model, time_split(table), {"low": 0.3, "0.5": 0.5})
    assert len(m) == 6
    assert set(m["set"]) == {"train", "test", "covid"} and set(m["rule"]) == {"low", "0.5"}


def test_odds_ratios_read_in_plain_units(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    odds = odds_ratios(model)
    franchise = odds[odds["feature"] == "is_franchise"].iloc[0]
    assert franchise["odds_ratio"] > 1.5                # built into the fixture
    assert franchise["compared_with"] == "no"
    budget = odds[odds["feature"] == "log_real_budget"].iloc[0]
    assert budget["value"] == "10x the real budget"
    # References are never rows of their own.
    for feature, ref in REFERENCE.items():
        assert str(ref) not in odds.loc[odds["feature"] == feature, "value"].tolist()
    assert np.allclose(odds["odds_ratio"], np.exp(odds["coefficient"]))


def test_budget_odds_ratio_undoes_the_scaling(table):
    # Refit without scaling by hand: the coefficient per unit of log budget must match.
    model = baseline_pipeline(c=1e6).fit(table[FEATURES], table[TARGET])
    scaler = model.named_steps["prepare"].named_transformers_["numeric"][-1]
    raw = model.named_steps["model"].coef_[0][0]
    budget = odds_ratios(model).query("feature == 'log_real_budget'").iloc[0]
    assert budget["coefficient"] == pytest.approx(raw / scaler.scale_[0])


def test_run_baseline_uses_the_training_hit_rate_as_the_threshold(table):
    splits = time_split(table)
    result = run_baseline(table, splits)
    assert result["thresholds"]["training hit rate"] == pytest.approx(splits["train"][TARGET].mean())
    assert result["c"] == result["tuning"].index[0]
