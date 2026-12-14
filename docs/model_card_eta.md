# Model card - Delivery-time (ETA) model


## Model details

Version `eta-1.0.0`; `Lasso` regression inside a scikit-learn pipeline whose first step is `build_features`; file `models/eta_pipeline.joblib`, SHA-256 `f25aff497ae0c92be5113079d482ed551ef06c1c274445d12f9bdac84290e555`. Owner: Order Intelligence team.


## Intended use

Show customers an estimated delivery time at checkout and inside order tracking. Not intended for rider pay, rider performance management or any decision about an individual rider or customer.


## Training data

9,568 synthetic orders (data/train.csv, January-April 2026, five cities) after the Part A cleaning; missing inputs imputed inside the pipeline with training-set statistics. Leak-free inputs only (see the leakage register in reports/partB_eta_model.md): actual prep time is excluded, restaurant average prep time is used.


## Metrics (held-out test set)

| metric | value |
|---|---|
| RMSE (min) | 5.581 |
| MAE (min) | 4.150 |
| R2 | 0.857 |
| mean baseline RMSE (min) | 14.750 |

By city:

| city | RMSE (min) |
|---|---|
| Bengaluru | 5.283 |
| Delhi | 5.478 |
| Hyderabad | 5.438 |
| Mumbai | 5.427 |
| Pune | 6.252 |

By distance band (short < 3 km, medium 3-7 km, long >= 7 km):

| band | RMSE (min) |
|---|---|
| distance missing | 14.157 |
| long | 6.303 |
| medium | 4.962 |
| short | 4.348 |


## Limitations

Errors grow with distance and are largest when distance is missing at request time; the model has no live traffic or actual kitchen-time signal; trained on 4 months of synthetic data, so seasonality (monsoon, festivals) is not covered.


## Ethical considerations

An over-optimistic ETA shifts frustration onto riders and support staff; show a range for long trips. City-level error differences should be monitored so that no city systematically receives worse estimates. No personal data is used as input.
