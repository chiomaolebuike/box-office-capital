import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES, TARGET, time_split
from src.models import (
    REFERENCE,
    baseline_pipeline,
    best_params,
    boosting_pipeline,
    bootstrap_auc_gap,
    budget_response,
    compare_models,
    importance_table,
    importance_wide,
    majority_model,
    metrics_table,
    odds_ratios,
    run_baseline,
    score,
    tune_boosting,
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


# ---------- gradient boosting and the comparison (#27) ----------

def test_boosting_fits_and_treats_an_unseen_category_as_missing(table):
    model = boosting_pipeline(max_iter=20).fit(table[FEATURES], table[TARGET])
    new = table.head(3).copy()
    new["language"] = "xx"                         # never in the training data
    p = model.predict_proba(new[FEATURES])[:, 1]
    assert ((p > 0) & (p < 1)).all()


def test_tune_boosting_tries_every_combination_best_first(table):
    grid = {"learning_rate": [0.1], "max_leaf_nodes": [3, 7], "max_iter": [10, 20],
            "min_samples_leaf": [20]}
    tuning = tune_boosting(time_split(table)["train"], grid)
    assert len(tuning) == 4 and tuning["mean_auc"].is_monotonic_decreasing
    params = best_params(tuning, grid)
    assert set(params) == set(grid) and isinstance(params["max_iter"], int)


def test_always_flop_calls_no_hits_and_ranks_at_chance(table):
    m = score(majority_model(table), table, threshold=0.35)
    assert m["called_hits"] == 0 and m["recall"] == 0.0 and m["roc_auc"] == 0.5
    assert m["accuracy"] == pytest.approx(1 - table[TARGET].mean())


def test_compare_models_has_a_row_per_set_and_model(table):
    models = {"flop": majority_model(table), "logistic": baseline_pipeline().fit(table[FEATURES], table[TARGET])}
    c = compare_models(models, time_split(table), threshold=0.35)
    assert len(c) == 6 and list(c["model"][:2]) == ["flop", "logistic"]
    assert (c["threshold"] == 0.35).all()


def test_a_model_compared_with_itself_has_no_gap(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    gap = bootstrap_auc_gap(model, model, table, samples=50)
    assert gap["gap"] == 0 and gap["low"] == 0 and gap["high"] == 0 and gap["share_b_better"] == 0


def test_bootstrap_gap_favours_the_better_model(table):
    flop = majority_model(table)                                      # AUC 0.5
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])   # franchise is built in
    gap = bootstrap_auc_gap(flop, model, table, samples=200)
    assert gap["gap"] > 0 and gap["low"] > 0 and gap["share_b_better"] == 1.0


def test_importance_has_a_row_per_model_and_feature_and_finds_the_signal(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    imp = importance_table({"logistic": model}, table, repeats=3)
    assert len(imp) == len(FEATURES) and set(imp["feature"]) == set(FEATURES)
    assert imp.iloc[0]["feature"] == "is_franchise"                   # the only real signal


def test_budget_response_sets_every_film_to_each_budget(table):
    model = baseline_pipeline().fit(table[FEATURES], table[TARGET])
    r = budget_response({"logistic": model}, table, [1e6, 1e8])
    assert list(r.index) == [1e6, 1e8] and list(r.columns) == ["logistic"]
    assert r["logistic"].between(0, 1).all()
    assert table["log_real_budget"].iloc[0] != 6                      # the input is left alone


def test_importance_wide_orders_models_and_features():
    long = pd.DataFrame({"model": ["a", "a", "b", "b"], "feature": ["x", "y", "x", "y"],
                         "auc_drop": [0.5, 0.1, 0.2, 0.3], "sd": 0.0})
    wide = importance_wide(long, ["b", "a"], labels={"y": "Why"})
    assert list(wide.columns) == ["b", "a"]
    assert list(wide.index) == ["x", "Why"]                     # sorted by the last model, "a"
    assert wide.loc["Why", "b"] == 0.3
