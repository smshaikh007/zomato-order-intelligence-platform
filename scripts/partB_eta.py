"""Part B Stage 1: delivery-time (ETA) regression.

Run:  PYTHONPATH=. python scripts/partB_eta.py
Protocol: every choice (k, penalty, hyper-parameters, final model) uses 5-fold CV on the training
set or the single ETA validation split; the test set is scored once, for the chosen model, at the end.
Writes experiments/experiment_log.csv, models/eta_pipeline.joblib, reports/partB_eta_model.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src import config, features as F, modeling as M
from src.reporting import Report, sha256_file

TARGET = config.ETA_TARGET
REPORT_PATH = config.REPORTS_DIR / "partB_eta_model.md"
ALPHA_GRID = np.logspace(-3, 2, 10)


def search_table(search, param: str) -> pd.DataFrame:
    res = pd.DataFrame(search.cv_results_)
    return pd.DataFrame({param: res[f"param_model__{param}"], "cv_rmse_mean": -res["mean_test_score"],
                         "cv_rmse_std": res["std_test_score"]})


def main() -> None:
    train, test = F.load_split()
    y, y_test = train[TARGET], test[TARGET]
    freq = F.restaurant_freq_counts(train)
    fit80, val20 = F.eta_validation_split(train)
    data_version = sha256_file(config.TRAIN)
    log = M.ExperimentLog(data_version)
    rep = Report("Part B Stage 1 - Delivery-time (ETA) regression")
    pipe = lambda model, linear: F.make_pipeline(model, freq, linear=linear)  # noqa: E731
    candidates: dict[str, dict] = {}  # name -> {pipe, cv, std, val, params}

    def track(run_id, name, p, params, notes=""):
        cv_mean, cv_std = M.cv_rmse(p, train, y)
        val = M.val_rmse(p, fit80, val20, TARGET)
        log.add(run_id, name, params, cv_mean, cv_std, val, notes)
        candidates[name] = {"pipe": p, "cv": cv_mean, "std": cv_std, "val": val, "params": params}
        print(f"[B1] {run_id:4s} {name:28s} cv_rmse={cv_mean:.3f}±{cv_std:.3f} val_rmse={val:.3f}")
        return cv_mean, cv_std, val

    # ------------------------------------------------------------------ 1. framing + baseline
    baseline_rmse = M.rmse(y_test, np.full(len(y_test), y.mean()))
    target_rmse = 0.7 * baseline_rmse
    rep.h2("1. Problem framing")
    rep.text(f"""
Business brief: *show customers a delivery time they can trust*. ML problem: **supervised regression** of
`delivery_time_min` (minutes from order to doorstep) from information available when the estimate is shown.
Success metric: **RMSE in minutes** on the held-out test set (MAE and R-squared reported alongside).
Baseline: predict the training-set mean ({y.mean():.2f} min) for every order -> **baseline test RMSE = {baseline_rmse:.3f} min**
(a reporting figure, not used for any choice). Success criterion: the final model must reduce test RMSE by at least
30 percent, i.e. reach **<= {target_rmse:.3f} min**.""")
    log.add("R01", "DummyRegressor(mean)", {"strategy": "mean"},
            *M.cv_rmse(pipe(DummyRegressor(), True), train, y),
            M.val_rmse(pipe(DummyRegressor(), True), fit80, val20, TARGET), "mean baseline")

    # ------------------------------------------------------------------ 2. features, rank, leakage
    lin_prep = F.make_pipeline(LinearRegression(), freq, linear=True)[:-1].fit(train)
    X_lin = np.asarray(lin_prep.transform(train))
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
    print(f"[B1] design-matrix rank = {rank}, columns incl. intercept = {X_lin.shape[1] + 1}")
    assert rank == X_lin.shape[1] + 1, "linear design matrix is rank-deficient"
    rep.h2("2. Feature engineering and leakage register")
    rep.text(f"""
`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (cuisine, rating, avg_prep_min, price_tier),
extracts the hour and a peak flag (19-21 inclusive), encodes hour cyclically (sin, cos), frequency-encodes `restaurant_id`
from a dictionary of training-set counts, and adds an interaction (`distance_x_rain` = distance x rain-or-heavy-rain indicator)
and a binned feature (`distance_band`: short < 3 km, medium 3-7 km, long >= 7 km). It is the **first step of every
pipeline** as `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`, so the counts are pickled
with the model and never recomputed from new data. The counts use no target, so computing them once on the full training
set (rather than per fold) leaks nothing about `delivery_time_min`.
Then a `ColumnTransformer` imputes (median / most frequent), scales numerics and one-hot encodes categoricals
(`handle_unknown="ignore"`; `drop="first"` for linear-family models, full one-hot for trees) - fitted on training data only.

Linear design-matrix check: rank of [1 | X] = **{rank}**, columns (incl. intercept) = **{X_lin.shape[1] + 1}** -> full column rank.""")
    rep.h3("Leakage register")
    rep.table(pd.DataFrame(F.LEAKAGE_REGISTER, columns=["column", "decision", "reason"]))

    # ------------------------------------------------------------------ 3. linear + kNN
    track("R02", "LinearRegression", pipe(LinearRegression(), True), {})
    knn_search = GridSearchCV(pipe(KNeighborsRegressor(), True), {"model__n_neighbors": list(range(3, 32, 2))},
                              cv=M.regression_kfold(), scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
    best_k = knn_search.best_params_["model__n_neighbors"]
    track("R03", "KNeighborsRegressor", pipe(KNeighborsRegressor(n_neighbors=best_k), True), {"n_neighbors": best_k})

    lin_full = pipe(LinearRegression(), True).fit(train, y)
    names = lin_full[-2].get_feature_names_out()
    scales = dict(zip(F.NUMERIC_FEATURES, lin_full[-2].named_transformers_["num"]["scale"].scale_))
    enc = lin_full[-2].named_transformers_["cat"]["onehot"]
    base_cat = {col: cats[0] for col, cats in zip(F.CATEGORICAL_FEATURES, enc.categories_)}
    coefs = pd.Series(lin_full[-1].coef_, index=names)
    top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
    rows = []
    for name, c in top3.items():
        kind, feat = name.split("__", 1)
        if kind == "num":
            meaning = f"+1 SD ({scales[feat]:.2f} units) of {feat} adds {c:.2f} min; per raw unit {c / scales[feat]:.2f} min"
        else:
            col = next(cc for cc in F.CATEGORICAL_FEATURES if feat.startswith(cc + "_"))
            meaning = f"{c:+.2f} min relative to the baseline category {col} = '{base_cat[col]}'"
        rows.append((name, c, meaning))
    rep.h2("3. Linear and distance-based models")
    rep.text("Mean 5-fold CV RMSE (shuffle, seed 42) for each odd k:")
    rep.table(search_table(knn_search, "n_neighbors"), digits=3)
    rep.text(f"Chosen k = **{best_k}** (lowest mean CV RMSE).")
    rep.text("Linear regression - three largest coefficients (numeric features are standardised; dummies are differences "
             "from the dropped baseline category, not absolute effects):")
    rep.table(pd.DataFrame(rows, columns=["feature", "coefficient", "meaning in minutes"]), digits=3)

    # ------------------------------------------------------------------ 4. regularisation
    rep.h2("4. Regularisation")
    reg_tables, chosen = {}, {}
    for run_id, name, est, grid in [
        ("R04", "Ridge", Ridge(), {"model__alpha": ALPHA_GRID}),
        ("R05", "Lasso", Lasso(max_iter=20000), {"model__alpha": ALPHA_GRID}),
        ("R06", "ElasticNet", ElasticNet(max_iter=20000), {"model__alpha": ALPHA_GRID, "model__l1_ratio": [0.2, 0.5, 0.8]}),
    ]:
        s = GridSearchCV(pipe(est, True), grid, cv=M.regression_kfold(), scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
        params = {k.replace("model__", ""): v for k, v in s.best_params_.items()}
        chosen[name] = s.best_estimator_
        reg_tables[name] = s
        track(run_id, name, pipe(clone(est).set_params(**params), True), params)
    for name in ["Ridge", "Lasso"]:
        rep.h3(f"{name}: CV RMSE over the alpha grid")
        rep.table(search_table(reg_tables[name], "alpha"), digits=4)
    en = pd.DataFrame(reg_tables["ElasticNet"].cv_results_)
    rep.h3("ElasticNet: best CV RMSE per l1_ratio")
    rep.table(en.groupby("param_model__l1_ratio")["mean_test_score"].max().mul(-1).rename("best_cv_rmse").reset_index(), digits=4)
    lasso = chosen["Lasso"]
    lasso_coef = pd.Series(lasso[-1].coef_, index=lasso[-2].get_feature_names_out())
    zeroed = lasso_coef[lasso_coef == 0].index.tolist()
    rep.text(f"Chosen strengths: Ridge alpha = {candidates['Ridge']['params']['alpha']:.4g}, Lasso alpha = "
             f"{candidates['Lasso']['params']['alpha']:.4g}, ElasticNet alpha = {candidates['ElasticNet']['params']['alpha']:.4g} "
             f"(l1_ratio {candidates['ElasticNet']['params']['l1_ratio']}).")
    rep.text(f"Lasso sets **{len(zeroed)}** of {len(lasso_coef)} coefficients exactly to zero: "
             + (", ".join(f"`{z}`" for z in zeroed) if zeroed else "none") +
             ". A zeroed dummy means that category is no different from its baseline category. Lasso can do this because "
             "its L1 penalty has a corner at zero: below a threshold the optimal coefficient is exactly 0 (soft-thresholding). "
             "Ridge's squared L2 penalty is smooth, so it shrinks coefficients towards zero proportionally but never reaches it.")

    # ------------------------------------------------------------------ 5. tree ensembles
    rf = pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True, n_jobs=-1, random_state=config.SEED), False)
    rf.fit(fit80, fit80[TARGET])
    rf_val_r2 = M.regression_metrics(val20[TARGET], rf.predict(val20))["r2"]
    rf_test_r2 = M.regression_metrics(y_test, rf.predict(test))["r2"]
    track("R07", "RandomForest(oob)", pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                                   random_state=config.SEED), False),
          {"n_estimators": 200, "min_samples_leaf": 5})
    tree_names = rf[-2].get_feature_names_out()
    impurity = pd.Series(rf[-1].feature_importances_, index=tree_names).sort_values(ascending=False).head(5)
    X_val_t = rf[:-1].transform(val20)
    perm = permutation_importance(rf[-1], X_val_t, val20[TARGET], n_repeats=5, random_state=config.SEED,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
    permutation = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False).head(5)

    xgb_prep = F.make_pipeline(XGBRegressor(), freq, linear=False)[:-1].fit(fit80)
    xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9,
                          early_stopping_rounds=50, random_state=config.SEED, n_jobs=-1)
    xgb_es.fit(xgb_prep.transform(fit80), fit80[TARGET], eval_set=[(xgb_prep.transform(val20), val20[TARGET])], verbose=False)
    best_iter = int(xgb_es.best_iteration)
    print(f"[B1] XGB early stopping best_iteration = {best_iter}")
    track("R08", "XGBoost(early-stopped n)", pipe(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4,
                                                                subsample=0.9, colsample_bytree=0.9,
                                                                random_state=config.SEED, n_jobs=-1), False),
          {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4}, "n from early stopping on ETA val split")
    rep.h2("5. Tree ensembles")
    rep.text("ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)` defined once in "
             "`src/features.py::eta_validation_split` and reused for every val_rmse, this comparison and XGBoost early stopping.")
    rep.table(pd.DataFrame([("random forest (200 trees, min_samples_leaf=5)", rf[-1].oob_score_, rf_val_r2, rf_test_r2)],
                           columns=["model", "OOB R2 (80% part)", "R2 on ETA val split", "test R2 (reporting only)"]), digits=4)
    rep.text(f"XGBoost with early stopping (patience 50, eval on the ETA validation split): best iteration = **{best_iter}**. "
             "Early stopping is used only for this single fit, never inside cross-validation or a search.")
    rep.h3("Top-5 random-forest features: impurity vs permutation (on the ETA val split)")
    rep.table(pd.DataFrame({"rank": range(1, 6), "impurity feature": impurity.index, "impurity": impurity.values,
                            "permutation feature": permutation.index, "permutation (RMSE increase)": permutation.values}), digits=4)
    rep.text("They can disagree because impurity importance is computed on training data and favours continuous, "
             "high-cardinality features with many split points, while permutation importance measures the actual loss of "
             "accuracy on held-out data and splits credit between correlated features (e.g. distance and distance_x_rain).")

    # ------------------------------------------------------------------ 6. tuning
    rf_grid = GridSearchCV(pipe(RandomForestRegressor(n_estimators=150, n_jobs=1, random_state=config.SEED), False),
                           {"model__max_depth": [None, 12], "model__min_samples_leaf": [5, 10, 20], "model__max_features": [0.5, 1.0]},
                           cv=M.regression_kfold(), scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
    xgb_rand = RandomizedSearchCV(
        pipe(XGBRegressor(random_state=config.SEED, n_jobs=1), False),
        {"model__n_estimators": randint(150, 700), "model__learning_rate": loguniform(0.01, 0.2),
         "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10),
         "model__reg_lambda": loguniform(0.1, 10)},
        n_iter=25, cv=M.regression_kfold(), scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=config.SEED,
    ).fit(train, y)
    for search, tag, label in [(rf_grid, "G", "RandomForest grid"), (xgb_rand, "S", "XGBoost random")]:
        res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(3)
        for i, (_, row) in enumerate(res.iterrows(), start=1):
            params = {k.replace("model__", ""): v for k, v in row["params"].items()}
            est = clone(search.estimator).set_params(**row["params"])
            val = M.val_rmse(est, fit80, val20, TARGET)
            name = f"{label} #{i}"
            log.add(f"R{tag}{i}", name, params, -row["mean_test_score"], row["std_test_score"], val,
                    "exhaustive grid (12 configs)" if tag == "G" else "randomised search (25 configs)")
            candidates[name] = {"pipe": est, "cv": -row["mean_test_score"], "std": row["std_test_score"], "val": val, "params": params}
            print(f"[B1] {name:28s} cv_rmse={-row['mean_test_score']:.3f} val_rmse={val:.3f}")

    # ------------------------------------------------------------------ choose + FINAL (only test use)
    best_name = min(candidates, key=lambda n: candidates[n]["cv"])
    best = candidates[best_name]
    final = clone(best["pipe"]).fit(train, y)
    pred = final.predict(test)
    test_m = M.regression_metrics(y_test, pred)
    log.add_final(best_name, best["params"], best["cv"], best["std"], best["val"], test_m,
                  "chosen by lowest mean CV RMSE; refit on full training set; test scored once")
    log_df = log.save()
    print(f"[B1] FINAL {best_name}: test RMSE={test_m['rmse']:.3f} MAE={test_m['mae']:.3f} R2={test_m['r2']:.4f} "
          f"(baseline {baseline_rmse:.3f}, target <= {target_rmse:.3f})")
    rep.h2("6. Validation protocol, tuning and experiment tracking")
    rep.text(f"""
Protocol: 5-fold CV (shuffle, seed 42) on the training set for every comparison and search; the ETA validation split for
`val_rmse` (fit on the other 80 percent); the test set is touched once, for the chosen model. Exhaustive grid search:
random forest (12 configurations). Randomised search: XGBoost (25 sampled configurations). The final model is the
candidate with the **lowest mean CV RMSE**: **{best_name}**. `data_version` = SHA-256 of `data/train.csv` = `{data_version}`.""")
    rep.table(log_df.drop(columns=["data_version"]), digits=4)
    met = test_m["rmse"] <= target_rmse
    rep.text(f"**Result (FINAL row):** test RMSE = {test_m['rmse']:.3f} min vs baseline {baseline_rmse:.3f} min -> "
             f"reduction of {(1 - test_m['rmse'] / baseline_rmse) * 100:.1f} percent; the 30 percent target is **{'met' if met else 'NOT met'}**. "
             f"Test MAE = {test_m['mae']:.3f} min, R2 = {test_m['r2']:.4f}.")

    # ------------------------------------------------------------------ 7. residuals by segment
    resid = y_test - pred
    seg = test.assign(pred=pred, resid=resid)
    seg["band"] = pd.cut(seg["distance_km"], F.DISTANCE_BINS, labels=F.DISTANCE_LABELS, right=False).astype(object)
    seg["band"] = seg["band"].fillna("distance missing")

    def seg_table(col, order):
        g = seg.groupby(col).agg(n=("resid", "size"), rmse=("resid", lambda r: float(np.sqrt((r ** 2).mean()))),
                                 resid_mean=("resid", "mean"), resid_std=("resid", "std"))
        return g.reindex(order).reset_index()

    city_t = seg_table("city", config.CITIES)
    band_t = seg_table("band", F.DISTANCE_LABELS + ["distance missing"])
    rep.h2("7. Residual and segment analysis (test set)")
    rep.text(f"Residual = actual - predicted. Mean = {resid.mean():.3f} min, standard deviation = {resid.std():.3f} min.")
    rep.h3("RMSE by city")
    rep.table(city_t, digits=3)
    rep.h3("RMSE by distance band (short < 3 km, medium 3-7 km, long >= 7 km; missing distance reported separately)")
    rep.table(band_t, digits=3)
    widening = band_t.set_index("band").loc[F.DISTANCE_LABELS, "resid_std"].is_monotonic_increasing
    worst = band_t.sort_values("rmse", ascending=False).iloc[0]
    rep.text(f"""
The error spread {'**widens with distance**' if widening else 'does **not** grow monotonically with distance'} in these bands
(residual SD {', '.join(f'{b}: {s:.2f}' for b, s in band_t.set_index('band')['resid_std'].items())} min).
{'For long trips the estimate should therefore be shown as a range (e.g. "35-45 min") rather than a single number, with the width growing with distance.' if widening else 'A single uniform range width is therefore acceptable.'}
In business terms: **a typical estimate is off by about {test_m['mae']:.1f} minutes** (MAE), and two thirds of orders land within
roughly +/-{resid.std():.0f} minutes of the estimate. Limitations: the model cannot see the actual kitchen time or live traffic,
so unexplained noise remains; it is least reliable for the **{worst['band']}** segment (RMSE {worst['rmse']:.2f} min),
where uncertainty should be communicated more conservatively.""")

    # ------------------------------------------------------------------ 8. artefact
    size_mb = M.save_model(final, config.ETA_PIPELINE)
    digest = sha256_file(config.ETA_PIPELINE)
    val_fit = clone(best["pipe"]).fit(fit80, fit80[TARGET])
    val_resid_sd = float((val20[TARGET] - val_fit.predict(val20)).std())
    import json
    json.dump({"model": best_name, "val_residual_std_min": val_resid_sd, "baseline_test_rmse": baseline_rmse,
               "test_rmse": test_m["rmse"], "train_mean": float(y.mean())},
              open(config.MODELS_DIR / "eta_meta.json", "w"), indent=2)
    import joblib
    reloaded = joblib.load(config.ETA_PIPELINE)
    five = reloaded.predict(test.head(5))
    assert np.allclose(five, pred[:5])
    print(f"[B1] saved {config.ETA_PIPELINE} ({size_mb:.3f} MB) sha256={digest}")
    rep.h2("8. Artefact")
    rep.text(f"`models/eta_pipeline.joblib` ({size_mb:.3f} MB, compress=3) - SHA-256 `{digest}`. Reloaded and used to predict "
             f"five test rows: {', '.join(f'{v:.2f}' for v in five)} min. The first pipeline step is "
             "`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.")
    rep.text("**Security note:** joblib/pickle files execute code when loaded - a model file must never be loaded from an untrusted source; "
             "verify the SHA-256 above before loading.")
    rep.write(REPORT_PATH)
    print(f"[B1] report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
