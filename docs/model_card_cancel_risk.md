# Model card - Cancellation-risk model


## Model details

Version `cancel-1.0.0`; (d) random forest, class weights inside a scikit-learn pipeline starting with `build_features`; decision threshold 0.54 chosen by business cost (INR 120 per missed cancellation, INR 15 per unnecessary confirmation) on training out-of-fold probabilities. File `models/cancel_pipeline.joblib`, SHA-256 `637b2a97dcbcdb4ac342e34e055119915f7d682a53961437f610c622569577f9`.


## Intended use

Rank orders at placement time so operations can send a proactive confirmation or, for the highest band, a human call. Not for refusing service, changing prices, or any automated action against a customer.


## Training data

9,568 synthetic orders with a 6.5% cancellation rate; post-outcome columns (refund_issued, delivery_time_min) excluded after a demonstrated leak (ROC-AUC near 1.0 with them).


## Metrics (held-out test set, at the chosen threshold)

| metric | value |
|---|---|
| PR-AUC | 0.3028 |
| no-skill PR-AUC (positive rate) | 0.0656 |
| recall | 0.5287 |
| precision | 0.2280 |
| cost INR per 1,000 orders | 5,474.4983 |

By city:

| city | PR-AUC | recall | precision | cost per 1,000 |
|---|---|---|---|---|
| Bengaluru | 0.1845 | 0.4242 | 0.1772 | 6,283.7838 |
| Delhi | 0.4130 | 0.5600 | 0.2222 | 4,566.6667 |
| Hyderabad | 0.2857 | 0.6207 | 0.2769 | 4,753.5211 |
| Mumbai | 0.3149 | 0.5862 | 0.1910 | 4,800.0000 |
| Pune | 0.4074 | 0.4878 | 0.2941 | 6,849.8943 |


## Limitations

PR-AUC around 0.3 means most flags are false alarms - acceptable only because a confirmation is cheap. Scores are not calibrated probabilities (class weighting shifts them up). Few positives per city make per-city metrics noisy.


## Ethical considerations

Payment mode (cash on delivery) is a strong driver; it can correlate with income or banking access, so flags must only trigger supportive contact, never refusal of cash orders. Per-city fairness is reviewed in reports/partE_serving_and_responsible_ai.md; a human reviews every high-risk band.
