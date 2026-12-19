# Part E - Serving, MLOps, monitoring and responsible AI

API: `app/main.py` (FastAPI) with `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`; Pydantic validation in `app/schemas.py`; models loaded once at start-up; both pipelines start with `build_features`. API checks, Docker evidence and the release-gate runs are in `docs/verification_log.md`. Model cards and decision records are in `docs/`.


## 1. Structured logging and metrics

`mlops/monitoring.py` keeps a **counter** (total predictions, total errors), a **gauge** (share of the last 100 cancel-risk predictions flagged) and a **latency distribution**. Every prediction appends one JSON line to `logs/predictions.jsonl` (timestamp, model version, endpoint, prediction, confidence, latency) - never the request body.

| percentile (200 requests) | latency ms |
|---|---|
| P50 | 45.988 |
| P95 | 113.349 |
| P99 | 148.694 |

Counters: predictions = 200, errors = 0; gauge = 0.14. P99 matters more than the average because it is the delay the slowest 1 in 100 customers actually experiences at checkout; an average hides those tail spikes, and at thousands of orders an hour the tail is dozens of customers every hour.

```json
{"timestamp": "2026-12-15T08:12:09.929+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 50.097}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 313.29}
{"timestamp": "2026-12-15T08:12:10.009+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.05919, "flag": 0}, "confidence": 0.9408, "latency_ms": 66.642}
{"timestamp": "2026-12-15T08:12:10.049+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 59.004}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 29.423}
{"timestamp": "2026-12-15T08:12:10.132+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.43469, "flag": 0}, "confidence": 0.5653, "latency_ms": 69.221}
{"timestamp": "2026-12-15T08:12:10.169+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 57.6}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 26.492}
{"timestamp": "2026-12-15T08:12:10.229+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.22032, "flag": 0}, "confidence": 0.7797, "latency_ms": 49.413}
{"timestamp": "2026-12-15T08:12:10.259+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 37.472}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 20.734}
{"timestamp": "2026-12-15T08:12:10.333+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.1266, "flag": 0}, "confidence": 0.8734, "latency_ms": 63.113}
{"timestamp": "2026-12-15T08:12:10.378+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.165}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 32.428}
{"timestamp": "2026-12-15T08:12:10.436+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.7485, "flag": 1}, "confidence": 0.7485, "latency_ms": 45.483}
{"timestamp": "2026-12-15T08:12:10.471+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 50.954}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 23.817}
{"timestamp": "2026-12-15T08:12:10.537+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.10556, "flag": 0}, "confidence": 0.8944, "latency_ms": 56.612}
{"timestamp": "2026-12-15T08:12:10.579+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 77.974}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 26.048}
{"timestamp": "2026-12-15T08:12:10.641+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.44712, "flag": 0}, "confidence": 0.5529, "latency_ms": 51.449}
{"timestamp": "2026-12-15T08:12:10.674+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 37.324}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 22.632}
{"timestamp": "2026-12-15T08:12:10.728+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.23417, "flag": 0}, "confidence": 0.7658, "latency_ms": 43.375}
{"timestamp": "2026-12-15T08:12:10.761+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.959}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 26.068}
{"timestamp": "2026-12-15T08:12:10.841+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.44248, "flag": 0}, "confidence": 0.5575, "latency_ms": 59.76}
{"timestamp": "2026-12-15T08:12:10.878+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 54.642}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 24.659}
{"timestamp": "2026-12-15T08:12:10.931+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.31034, "flag": 0}, "confidence": 0.6897, "latency_ms": 45.587}
```


## 2. Drift detection (reference = data/train.csv)

KS two-sample test and PSI (10 bins at reference quantiles, duplicate edges dropped, 1e-4 for empty bins). Missing values ignored for numeric inputs; weather PSI over clear / rain / heavy_rain / missing (missing weather: train 193 of 9,568, test 46 of 2,392). Status: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant drift.


### (a) test set vs training set

| feature | role | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0025 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear/rain/heavy_rain/missing) | model feature | 4 |  |  | 0.0007 | no drift |


### (b) shifted test set: distance_km + 4, 414 rows relabelled heavy_rain (seed 42) to reach 25% = 598 rows

| feature | role | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | model feature | 10 | 0.6178 | 3.41e-321 | 4.9036 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear/rain/heavy_rain/missing) | model feature | 4 |  |  | 0.2326 | significant drift |

**Retraining rule.** If any model feature shows PSI > 0.2 for two consecutive weekly checks, or the ETA rolling RMSE on delivered orders exceeds the release gate, we retrain on the latest 120 days and re-run all release gates before promotion. PSI between 0.1 and 0.2 opens a monitoring ticket and a manual review of the affected segment, without automatic retraining.


## 3. Responsible AI


### (i) Fairness by city (cancel-risk model at the chosen threshold, test set)

| city | orders | actual cancellations | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1525 | 0.4242 | 0.1340 | 0.1772 |
| Delhi | 450 | 25 | 0.1400 | 0.5600 | 0.1153 | 0.2222 |
| Hyderabad | 426 | 29 | 0.1526 | 0.6207 | 0.1184 | 0.2769 |
| Mumbai | 525 | 29 | 0.1695 | 0.5862 | 0.1452 | 0.1910 |
| Pune | 473 | 41 | 0.1438 | 0.4878 | 0.1111 | 0.2941 |

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.0295 |
| equal-opportunity difference (max - min TPR) | 0.1964 |
| selection ratio (min / max selection rate) | 0.8258 |

Selection ratio 0.826 is above the 0.80 flag line. Interpretation: each city has only about 31 actual cancellations in the test set, so the equal-opportunity difference of 0.196 is about 6 orders in a typical city; a chi-square test of caught versus missed cancellations across cities gives p = 0.53 (4 degrees of freedom), so the recall gap is not statistically significant; city is also not a model input for any person-level attribute - differences come from the mix of distance, weather and payment mode in each city. Mitigation: monitor per-city TPR monthly and, if a gap persists, use per-city thresholds that equalise TPR; trade-off: equalising recall raises the false-positive rate (and confirmation-call cost) in the city whose threshold is lowered.


### (ii) Privacy - classification of every column of every generated file

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique transaction key, links straight to one customer's order |
| orders.csv | customer_id | direct identifier | stable key for one person (pseudonymous, but re-identifies via the customer table) |
| orders.csv | restaurant_id | non-identifying | identifies a business, not a person |
| orders.csv | order_ts | quasi-identifier | exact time narrows down who ordered, especially combined with city/distance |
| orders.csv | city | quasi-identifier | location attribute |
| orders.csv | items | non-identifying | basket size |
| orders.csv | order_value_inr | non-identifying | amount; sensitive financial-ish but not identifying alone |
| orders.csv | distance_km | quasi-identifier | with restaurant_id it constrains the delivery address |
| orders.csv | prep_time_min | non-identifying | kitchen process |
| orders.csv | rider_load | non-identifying | dispatch state |
| orders.csv | weather | non-identifying | environment |
| orders.csv | payment_mode | non-identifying | category only, no instrument number |
| orders.csv | promo_used | non-identifying | flag |
| orders.csv | delivery_time_min | non-identifying | outcome |
| orders.csv | cancelled | non-identifying | outcome |
| orders.csv | refund_issued | non-identifying | outcome |
| restaurants.csv | restaurant_id | non-identifying | business key |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| customers.csv | customer_id | direct identifier | key for one person |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders | quasi-identifier | behavioural fingerprint when combined |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural fingerprint when combined |
| customers.csv | promo_share | quasi-identifier | behavioural fingerprint when combined |
| customers.csv | late_night_share | quasi-identifier | reveals daily routine |
| interactions.csv | user_id | direct identifier | key for one panel user |
| interactions.csv | restaurant_id | quasi-identifier | the set of rated restaurants can single out a user |
| interactions.csv | rating | non-identifying | score |
| tickets.csv | ticket_id | direct identifier | links to the customer who raised it |
| tickets.csv | text | quasi-identifier | free text can contain names, phone numbers or addresses |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | direct identifier | transaction key |
| help_center.json | doc_id | non-identifying | policy id |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic question |
| golden_set.json | expected_doc_id | non-identifying | policy id |

*Pseudonymisation* replaces identifiers with a consistent token that can be re-linked by whoever holds the key or mapping. *Anonymisation* irreversibly removes the link so that no one, with any additional data, can re-identify the person. **Decision:** prediction logs store identifiers **not at all** - the API does not even accept customer_id or order_id, and a log line holds only model version, endpoint, prediction, confidence and latency. Debugging and drift monitoring need aggregates, not people; if a future use case needs to join logs to orders, a keyed-hash pseudonym of order_id (key held outside the log store, 90-day retention) is the most we would allow.


### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` (decision records and risk register).


### (iv) Human oversight - cancel-risk bands

Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: 0.54 is the cost-optimal threshold for a INR 15 confirmation, 0.70 the cost-optimal threshold if the contact is a INR 60 human call (assumed cost). Volumes are measured on the test set and scaled to 1,000 orders.

| band | probability | action | orders per 1,000 | of which cancel per 1,000 | expected cost INR per 1,000 orders | how the cost arises |
|---|---|---|---|---|---|---|
| low | p < 0.54 | no action | 847.8 | 30.9 | 3,712.4 | missed cancellations: 30.9 x INR 120 |
| medium | 0.54 <= p < 0.70 | proactive confirmation message | 107.4 | 18.0 | 1,611.6 | contact cost: INR 15 per order contacted |
| high | p >= 0.70 | human support call | 44.7 | 16.7 | 2,683.9 | contact cost: INR 60 per order contacted |

A human reviews every high-band order before any irreversible action; the model never cancels an order on its own.


## Author's summary

The API is fast: over 200 requests, half came back in under 46 ms (P50) and even the slowest 1% took at most 149 ms (P99). P99 matters most because it is the real wait for the slowest 1 in 100 customers. For drift, the real test data showed no drift (highest PSI 0.0025). When I changed the data on purpose, adding 4 km to distance and making 25% of orders heavy rain, the system caught both (PSI 4.90 for distance and 0.23 for weather, above the 0.2 danger line). The rule is to retrain if any feature stays above 0.2 for two weeks in a row. For fairness, the selection ratio between cities is 0.826, which passes the 0.80 rule. The equal-opportunity difference of 0.196 looks high, but each city has only about 31 cancellations, so the gap is just a few orders and is not statistically significant. I would check it every month by city, and if the gap stays, use a separate threshold for each city, which would mean more useless alerts and call costs there. For human oversight, orders are split into three bands: low risk below 0.54 gets no action (848 per 1,000), medium from 0.54 to 0.70 gets a confirmation message (107), and high at 0.70 or above gets a call from a support person (45). The model never cancels an order by itself, and a human looks at every high-risk order first.
