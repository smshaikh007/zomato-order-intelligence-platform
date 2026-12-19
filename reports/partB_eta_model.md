# Part B Stage 1 - Delivery-time (ETA) regression


## 1. Problem framing

Business brief: *show customers a delivery time they can trust*. ML problem: **supervised regression** of
`delivery_time_min` (minutes from order to doorstep) from information available when the estimate is shown.
Success metric: **RMSE in minutes** on the held-out test set (MAE and R-squared reported alongside).
Baseline: predict the training-set mean (53.92 min) for every order -> **baseline test RMSE = 14.750 min**
(a reporting figure, not used for any choice). Success criterion: the final model must reduce test RMSE by at least
30 percent, i.e. reach **<= 10.325 min**.


## 2. Feature engineering and leakage register

`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (cuisine, rating, avg_prep_min, price_tier),
extracts the hour and a peak flag (19-21 inclusive), encodes hour cyclically (sin, cos), frequency-encodes `restaurant_id`
from a dictionary of training-set counts, and adds an interaction (`distance_x_rain` = distance x rain-or-heavy-rain indicator)
and a binned feature (`distance_band`: short < 3 km, medium 3-7 km, long >= 7 km). It is the **first step of every
pipeline** as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the counts are pickled
with the model and never recomputed from new data. The counts use no target, so computing them once on the full training
set (rather than per fold) leaks nothing about `delivery_time_min`.
Then a `ColumnTransformer` imputes (median / most frequent), scales numerics and one-hot encodes categoricals
(`handle_unknown="ignore"`; `drop="first"` for linear-family models, full one-hot for trees) - fitted on training data only.

Linear design-matrix check: rank of [1 | X] = **30**, columns (incl. intercept) = **30** -> full column rank.


### Leakage register

| column | decision | reason |
|---|---|---|
| order_id | excluded | Row identifier; carries no causal signal and would let a model memorise rows. |
| customer_id | excluded | Personal identifier; high-cardinality, privacy risk, no generalisable signal. |
| restaurant_id | transformed | Not used raw; frequency-encoded (training counts) and joined to restaurant attributes. |
| delivery_time_min | excluded (target) | ETA target; for the cancel model it is only known after delivery (leak). |
| cancelled | excluded | Outcome recorded after the order; target of the cancel model, leak for ETA. |
| refund_issued | excluded | Recorded after the outcome; equals 1 for every cancelled order (direct leak). |
| is_value_outlier | excluded | Audit flag from Part A, not a business input. |
| prep_time_min | excluded | Actual kitchen time, only known after the food is ready; restaurant avg_prep_min is used instead. |
| rider_load | kept | Orders already assigned to the rider is dispatch-system state known when the estimate is shown and at order time. |
| order_ts | transformed | Used only through hour, sin/cos hour and peak flag, all known at order time. |


## 3. Linear and distance-based models

Mean 5-fold CV RMSE (shuffle, seed 42) for each odd k:

| n_neighbors | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.144 | 0.201 |
| 5 | 7.745 | 0.213 |
| 7 | 7.552 | 0.214 |
| 9 | 7.464 | 0.221 |
| 11 | 7.421 | 0.249 |
| 13 | 7.398 | 0.248 |
| 15 | 7.396 | 0.252 |
| 17 | 7.407 | 0.245 |
| 19 | 7.409 | 0.243 |
| 21 | 7.428 | 0.238 |
| 23 | 7.450 | 0.244 |
| 25 | 7.469 | 0.235 |
| 27 | 7.490 | 0.234 |
| 29 | 7.503 | 0.235 |
| 31 | 7.519 | 0.235 |

Chosen k = **15** (lowest mean CV RMSE).

Linear regression - three largest coefficients (numeric features are standardised; dummies are differences from the dropped baseline category, not absolute effects):

| feature | coefficient | meaning in minutes |
|---|---|---|
| cat__weather_heavy_rain | 14.036 | +14.04 min relative to the baseline category weather = 'clear' |
| num__distance_km | 11.017 | +1 SD (2.71 units) of distance_km adds 11.02 min; per raw unit 4.06 min |
| cat__weather_rain | 5.961 | +5.96 min relative to the baseline category weather = 'clear' |


## 4. Regularisation


### Ridge: CV RMSE over the alpha grid

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.0010 | 5.4176 | 0.1701 |
| 0.0036 | 5.4176 | 0.1701 |
| 0.0129 | 5.4176 | 0.1701 |
| 0.0464 | 5.4176 | 0.1701 |
| 0.1668 | 5.4176 | 0.1701 |
| 0.5995 | 5.4175 | 0.1701 |
| 2.1544 | 5.4175 | 0.1701 |
| 7.7426 | 5.4180 | 0.1702 |
| 27.8256 | 5.4248 | 0.1707 |
| 100.0000 | 5.4794 | 0.1732 |


### Lasso: CV RMSE over the alpha grid

| alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 0.0010 | 5.4170 | 0.1700 |
| 0.0036 | 5.4158 | 0.1697 |
| 0.0129 | 5.4134 | 0.1696 |
| 0.0464 | 5.4221 | 0.1692 |
| 0.1668 | 5.5446 | 0.1748 |
| 0.5995 | 6.1736 | 0.1709 |
| 2.1544 | 7.6319 | 0.1655 |
| 7.7426 | 11.9280 | 0.2612 |
| 27.8256 | 14.5551 | 0.2913 |
| 100.0000 | 14.5551 | 0.2913 |


### ElasticNet: best CV RMSE per l1_ratio

| param_model__l1_ratio | best_cv_rmse |
|---|---|
| 0.2000 | 5.4177 |
| 0.5000 | 5.4173 |
| 0.8000 | 5.4166 |

Chosen strengths: Ridge alpha = 2.154, Lasso alpha = 0.01292, ElasticNet alpha = 0.003594 (l1_ratio 0.8).

Lasso sets **12** of 29 coefficients exactly to zero: `num__items`, `num__rating`, `num__hour_sin`, `num__restaurant_freq`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_North Indian`, `cat__cuisine_Pizza`, `cat__distance_band_medium`. A zeroed dummy means that category is no different from its baseline category. Lasso can do this because its L1 penalty has a corner at zero: below a threshold the optimal coefficient is exactly 0 (soft-thresholding). Ridge's squared L2 penalty is smooth, so it shrinks coefficients towards zero proportionally but never reaches it.


## 5. Tree ensembles

ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)` defined once in `src/features.py::eta_validation_split` and reused for every val_rmse, this comparison and XGBoost early stopping.

| model | OOB R2 (80% part) | R2 on ETA val split | test R2 (reporting only) |
|---|---|---|---|
| random forest (200 trees, min_samples_leaf=5) | 0.8369 | 0.8358 | 0.8320 |

XGBoost with early stopping (patience 50, eval on the ETA validation split): best iteration = **177**. Early stopping is used only for this single fit, never inside cross-validation or a search.


### Top-5 random-forest features: impurity vs permutation (on the ETA val split)

| rank | impurity feature | impurity | permutation feature | permutation (RMSE increase) |
|---|---|---|---|---|
| 1 | num__distance_km | 0.6698 | num__distance_km | 9.8679 |
| 2 | num__avg_prep_min | 0.1292 | num__avg_prep_min | 2.8860 |
| 3 | num__distance_x_rain | 0.0571 | num__distance_x_rain | 1.4010 |
| 4 | num__rider_load | 0.0305 | num__rider_load | 0.7321 |
| 5 | num__is_peak | 0.0238 | num__is_peak | 0.7150 |

They can disagree because impurity importance is computed on training data and favours continuous, high-cardinality features with many split points, while permutation importance measures the actual loss of accuracy on held-out data and splits credit between correlated features (e.g. distance and distance_x_rain).


## 6. Validation protocol, tuning and experiment tracking

Protocol: 5-fold CV (shuffle, seed 42) on the training set for every comparison and search; the ETA validation split for
`val_rmse` (fit on the other 80 percent); the test set is touched once, for the chosen model. Exhaustive grid search:
random forest (12 configurations). Randomised search: XGBoost (25 sampled configurations). The final model is the
candidate with the **lowest mean CV RMSE**: **Lasso**. `data_version` = SHA-256 of `data/train.csv` = `243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`.

| run_id | model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|
| R01 | DummyRegressor(mean) | {"strategy": "mean"} | 14.5551 | 0.2913 | 14.3093 |  |  |  | mean baseline |
| R02 | LinearRegression | {} | 5.4176 | 0.1701 | 5.4230 |  |  |  |  |
| R03 | KNeighborsRegressor | {"n_neighbors": 15} | 7.3963 | 0.2523 | 7.3274 |  |  |  |  |
| R04 | Ridge | {"alpha": 2.1544346900318843} | 5.4175 | 0.1701 | 5.4218 |  |  |  |  |
| R05 | Lasso | {"alpha": 0.01291549665014884} | 5.4134 | 0.1696 | 5.4091 |  |  |  |  |
| R06 | ElasticNet | {"alpha": 0.003593813663804626, "l1_ratio": 0.8} | 5.4166 | 0.1699 | 5.4167 |  |  |  |  |
| R07 | RandomForest(oob) | {"min_samples_leaf": 5, "n_estimators": 200} | 5.8492 | 0.1656 | 5.7982 |  |  |  |  |
| R08 | XGBoost(early-stopped n) | {"learning_rate": 0.05, "max_depth": 4, "n_estimators": 178} | 5.5462 | 0.1681 | 5.5301 |  |  |  | n from early stopping on ETA val split |
| RG1 | RandomForest grid #1 | {"max_depth": 12, "max_features": 0.5, "min_samples_leaf": 5} | 5.8267 | 0.1671 | 5.7729 |  |  |  | exhaustive grid (12 configs) |
| RG2 | RandomForest grid #2 | {"max_depth": null, "max_features": 0.5, "min_samples_leaf": 5} | 5.8317 | 0.1724 | 5.7881 |  |  |  | exhaustive grid (12 configs) |
| RG3 | RandomForest grid #3 | {"max_depth": 12, "max_features": 1.0, "min_samples_leaf": 5} | 5.8450 | 0.1633 | 5.7866 |  |  |  | exhaustive grid (12 configs) |
| RS1 | XGBoost random #1 | {"colsample_bytree": 0.815876852955632, "learning_rate": 0.05799370652786116, "max_depth": 2, "min_child_weight": 9, "n_estimators": 306, "reg_lambda": 4.02155452669029, "subsample": 0.6298202574719083} | 5.5020 | 0.1779 | 5.4854 |  |  |  | randomised search (25 configs) |
| RS2 | XGBoost random #2 | {"colsample_bytree": 0.9452413703502374, "learning_rate": 0.06470376604234768, "max_depth": 3, "min_child_weight": 1, "n_estimators": 197, "reg_lambda": 0.5516155550704797, "subsample": 0.8675365010654429} | 5.5180 | 0.1766 | 5.5365 |  |  |  | randomised search (25 configs) |
| RS3 | XGBoost random #3 | {"colsample_bytree": 0.7727780074568463, "learning_rate": 0.023927528765580644, "max_depth": 4, "min_child_weight": 3, "n_estimators": 393, "reg_lambda": 1.5304852121831465, "subsample": 0.6185801650879991} | 5.5296 | 0.1853 | 5.5080 |  |  |  | randomised search (25 configs) |
| FINAL | Lasso | {"alpha": 0.01291549665014884} | 5.4134 | 0.1696 | 5.4091 | 5.5811 | 4.1495 | 0.8568 | chosen by lowest mean CV RMSE; refit on full training set; test scored once |

**Result (FINAL row):** test RMSE = 5.581 min vs baseline 14.750 min -> reduction of 62.2 percent; the 30 percent target is **met**. Test MAE = 4.150 min, R2 = 0.8568.


## 7. Residual and segment analysis (test set)

Residual = actual - predicted. Mean = 0.007 min, standard deviation = 5.582 min.


### RMSE by city

| city | n | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.283 | 0.003 | 5.288 |
| Mumbai | 525 | 5.427 | 0.189 | 5.428 |
| Delhi | 450 | 5.478 | 0.166 | 5.481 |
| Hyderabad | 426 | 5.438 | -0.049 | 5.444 |
| Pune | 473 | 6.252 | -0.292 | 6.252 |


### RMSE by distance band (short < 3 km, medium 3-7 km, long >= 7 km; missing distance reported separately)

| band | n | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| short | 943 | 4.348 | 0.109 | 4.349 |
| medium | 1027 | 4.962 | -0.303 | 4.955 |
| long | 331 | 6.303 | 0.276 | 6.307 |
| distance missing | 91 | 14.157 | 1.472 | 14.158 |

The error spread **widens with distance** in these bands
(residual SD short: 4.35, medium: 4.96, long: 6.31, distance missing: 14.16 min).
For long trips the estimate should therefore be shown as a range (e.g. "35-45 min") rather than a single number, with the width growing with distance.
In business terms: **a typical estimate is off by about 4.1 minutes** (MAE), and two thirds of orders land within
roughly +/-6 minutes of the estimate. Limitations: the model cannot see the actual kitchen time or live traffic,
so unexplained noise remains; it is least reliable for the **distance missing** segment (RMSE 14.16 min),
where uncertainty should be communicated more conservatively.


## 8. Artefact

`models/eta_pipeline.joblib` (0.003 MB, compress=3) - SHA-256 `f25aff497ae0c92be5113079d482ed551ef06c1c274445d12f9bdac84290e555`. Reloaded and used to predict five test rows: 50.10, 59.00, 57.60, 37.47, 58.17 min. The first pipeline step is `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.

**Security note:** joblib/pickle files execute code when loaded - a model file must never be loaded from an untrusted source; verify the SHA-256 above before loading.


## Author's summary

I chose Lasso because it had the lowest error in 5-fold cross-validation (CV RMSE 5.41 min) out of the 15 experiments I ran. XGBoost (5.50) and Random Forest (5.83) were worse, and Linear, Ridge and ElasticNet were almost the same at around 5.42, so Lasso was only a little ahead of them, but it is also simple, very small (0.003 MB) and fast to predict. Compared to the baseline that just predicts the average (14.75 min), Lasso got 5.58 min on the test data, which I ran only once at the end. That is about 62% better, much more than the 30% target in the brief. For customers this means the ETA they see is usually right to within about 4-6 minutes.
