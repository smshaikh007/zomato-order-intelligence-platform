# Part B Stage 2 - Cancellation-risk classifier


## 1. Framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled before delivery). Prediction is made at order time.

| set | completed (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

'Never cancelled' dummy accuracy on test = **0.9344**; no-skill PR-AUC = positive rate = **0.0656**.

Accuracy is dominated by the 93 percent majority, so a model that never flags anything already scores about 0.93 while catching zero cancellations. ROC-AUC rewards ranking the many easy negatives and looks flattering under imbalance, whereas precision-recall AUC focuses on how well the rare positives are found and how clean the flags are, which is what the operations team pays for.


## 2. Leakage audit with evidence

A plain logistic regression that also sees `refund_issued` and `delivery_time_min` reaches test **ROC-AUC = 0.9978** - suspiciously close to perfect. `refund_issued` is set to 1 for every cancelled order *after* the outcome, and `delivery_time_min` is only known once the order has been delivered; neither exists when the order is placed. Both are removed and the leak-free feature set of Stage 1 is used for everything below.

Updated leakage register for order time (same availability decision as Stage 1 for prep_time_min and rider_load):

| column | decision | reason |
|---|---|---|
| order_id | excluded | Row identifier; carries no causal signal and would let a model memorise rows. |
| customer_id | excluded | Personal identifier; high-cardinality, privacy risk, no generalisable signal. |
| restaurant_id | transformed | Not used raw; frequency-encoded (training counts) and joined to restaurant attributes. |
| delivery_time_min | excluded | Known only after delivery; demonstrated leak (see AUC above). |
| cancelled | target | Label of this model. |
| refund_issued | excluded | Post-outcome: 1 for every cancelled order; demonstrated leak. |
| is_value_outlier | excluded | Audit flag from Part A, not a business input. |
| prep_time_min | excluded | Actual kitchen time, only known after the food is ready; restaurant avg_prep_min is used instead. |
| rider_load | kept | Orders already assigned to the rider is dispatch-system state known when the estimate is shown and at order time. |
| order_ts | transformed | Used only through hour, sin/cos hour and peak flag, all known at order time. |


## 3. Logistic regression

| model (threshold 0.5) | TN | FP | FN | TP | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| default | 2228 | 7 | 143 | 14 | 0.6667 | 0.0892 | 0.1573 |
| class_weight='balanced' | 1656 | 579 | 40 | 117 | 0.1681 | 0.7452 | 0.2743 |

Hand check (default model) from the confusion cells: precision = TP/(TP+FP) = 0.6667, recall = TP/(TP+FN) = 0.0892, F1 = 2PR/(P+R) = 0.1573 - asserted equal to scikit-learn's values.

Class predictions vs predicted probabilities for five test orders (the class is just probability >= 0.5):

| order_id | P(cancel) | predicted class | actual |
|---|---|---|---|
| 100376 | 0.0213 | 0 | 0 |
| 105045 | 0.2237 | 0 | 0 |
| 105272 | 0.0095 | 0 | 0 |
| 104708 | 0.0076 | 0 | 0 |
| 101619 | 0.5339 | 1 | 1 |

With default weights almost no probability crosses 0.5, so the default model rarely flags anything; balanced class weights shift probabilities up, trading precision for much higher recall.


## 4. Resampling inside the validation loop - five approaches

Stratified 5-fold CV (shuffle=True, random_state=42), identical folds for every approach; metrics at threshold 0.5 except the two AUCs. SMOTE sits inside an `imblearn.pipeline.Pipeline` (`features -> prep -> sampler -> model`): imblearn calls the sampler only during `fit`, so only the training folds are oversampled; validation folds and the test set are never resampled.

| approach | precision | recall | F1 | PR-AUC | ROC-AUC | PR-AUC fold SD |
|---|---|---|---|---|---|---|
| (d) random forest, class weights | 0.1988 | 0.5351 | 0.2896 | 0.2608 | 0.7752 | 0.0381 |
| (a) logistic regression, default | 0.5164 | 0.0527 | 0.0950 | 0.2601 | 0.7792 | 0.0345 |
| (e) XGBoost, scale_pos_weight | 0.1707 | 0.6166 | 0.2670 | 0.2594 | 0.7745 | 0.0300 |
| (c) logistic regression + SMOTE (train folds only) | 0.1534 | 0.6886 | 0.2508 | 0.2476 | 0.7745 | 0.0301 |
| (b) logistic regression, class weights | 0.1508 | 0.6822 | 0.2469 | 0.2468 | 0.7768 | 0.0301 |

Best by mean CV PR-AUC: **(d) random forest, class weights**. The gap to the runner-up ((a) logistic regression, default) is 0.0007, which is **smaller than one fold standard deviation**, so this is a statistical near-tie; we still pick by the stated criterion.


## 5. Interpretable tree and pruning

| tree | depth | leaves | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|---|---|
| unpruned (no depth limit) | 21 | 745 | 1.0000 | 0.0830 | 0.9170 |
| pruned (max_depth=4, min_samples_leaf=50) | 4 | 14 | 0.2033 | 0.2041 | -0.0008 |

Pruning cuts the train-test PR-AUC gap from 0.917 to -0.001: the unpruned tree memorises the training set, the pruned tree generalises.

Root-node Gini by hand: 1 - (p0^2 + p1^2) with p1 = 0.065426 -> **0.1222916096**; library `tree_.impurity[0]` = **0.1222916096** (asserted equal within 1e-9).

Pruned tree rules (depth <= 4):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```


## 6. Threshold tuning by business cost

Out-of-fold probabilities of **(d) random forest, class weights** on the training set; cost per 1,000 orders = (120 x FN + 15 x FP) / n x 1000, swept from 0.05 to 0.95 in steps of 0.01. Selected sweep points:

| threshold | cost_per_1000 |
|---|---|
| 0.05 | 13,948.06 |
| 0.10 | 13,070.13 |
| 0.15 | 11,376.99 |
| 0.20 | 9,809.26 |
| 0.25 | 8,581.73 |
| 0.30 | 7,495.30 |
| 0.35 | 6,778.85 |
| 0.40 | 6,252.09 |
| 0.45 | 5,836.64 |
| 0.50 | 5,770.80 |
| 0.54 | 5,683.01 |
| 0.55 | 5,769.23 |
| 0.60 | 5,915.03 |
| 0.65 | 6,154.89 |
| 0.70 | 6,524.87 |
| 0.75 | 7,133.15 |
| 0.80 | 7,548.60 |
| 0.85 | 7,816.68 |
| 0.90 | 7,851.17 |
| 0.95 | 7,851.17 |

Lowest training-OOF cost at **threshold = 0.54** (5683.0 INR / 1,000 orders), saved to `models/cancel_threshold.json`. Applied unchanged to the test set:

| threshold | TP | FP | FN | TN | precision | recall | pr_auc | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| 0.5400 | 83 | 281 | 74 | 1954 | 0.2280 | 0.5287 | 0.3028 | 5,474.4983 |
| 0.5000 | 93 | 358 | 64 | 1877 | 0.2062 | 0.5924 | 0.3028 | 5,455.6856 |

On the test set the cost-tuned threshold costs **5474.5 INR per 1,000 orders** versus **5455.7** at 0.5 (+18.8); flagging nothing would cost 7876.3. Because a missed cancellation costs 8 times a confirmation call, the cost-optimal rule flags far more orders than a precision-oriented rule would. The chosen threshold is not 'low' on this model's scale because class weighting already shifts its scores upward (the scores are not calibrated probabilities). On the test set 0.5 happens to be marginally cheaper; the difference is within the noise of about 157 test cancellations (a handful of orders), and choosing 0.5 after looking at the test set would be test-set tuning, so the training-OOF threshold is kept.


## 7. Explanation with SHAP (XGBoost, TreeExplainer, log-odds margin)

Global importance - top five features by mean |SHAP| on the test set:

| feature | mean |SHAP| |
|---|---|
| num__rider_load | 0.4889 |
| num__distance_km | 0.4626 |
| num__order_value_inr | 0.4409 |
| cat__payment_mode_cod | 0.4225 |
| num__promo_used | 0.2599 |

| order | order_id | P(cancel) | base value | raw margin | base + sum SHAP | top-3 contributions |
|---|---|---|---|---|---|---|
| highest risk | 107570 | 0.9518 | -0.0003 | 2.9834 | 2.9834 | num__distance_km +0.900; cat__weather_heavy_rain +0.858; cat__payment_mode_cod +0.547 |
| median risk | 102772 | 0.2755 | -0.0003 | -0.9670 | -0.9670 | cat__payment_mode_cod -0.376; num__distance_km -0.347; num__order_value_inr -0.212 |
| lowest risk | 104266 | 0.0014 | -0.0003 | -6.5759 | -6.5759 | num__avg_prep_min -1.653; num__rider_load -1.380; num__promo_used -1.101 |

Additivity asserted for all three orders: |base value + sum of SHAP values - raw log-odds margin| < 1e-4.

- **highest risk** (order 107570, P = 0.95): distance km = 10.66 raises the risk, weather is heavy rain raises the risk, payment mode is cod raises the risk; ops: confirm this order with the customer before dispatching a rider.

- **median risk** (order 102772, P = 0.28): payment mode is not cod lowers the risk, distance km = unknown (imputed) lowers the risk, order value inr = 743.0 lowers the risk; ops: no action needed beyond normal tracking.

- **lowest risk** (order 104266, P = 0.00): avg prep min = 30.9 lowers the risk, rider load = 0.0 lowers the risk, promo used = 1 lowers the risk; ops: no action needed; it is very unlikely to be cancelled.


## 8. Artefacts

`models/cancel_pipeline.joblib` (2.777 MB, SHA-256 `637b2a97dcbcdb4ac342e34e055119915f7d682a53961437f610c622569577f9`), first step `FunctionTransformer(build_features, ...)`; `models/cancel_threshold.json` holds threshold 0.54. Never load a model file from an untrusted source.


## Author's summary

I picked threshold 0.54 because it gave the lowest total cost when I tried every threshold from 0.05 to 0.95 on the out-of-fold train predictions. I did not use the test data to choose it. The model is a Random Forest with class weights, which had the best PR-AUC in cross-validation, though it was basically tied with the second model (only 0.0007 ahead). Missing a cancellation costs ₹120, but a false alert only costs a ₹15 confirmation call, so one miss is 8 times worse than one wrong alert. Compared to flagging nothing (₹7,876 per 1,000 orders), the 0.54 threshold brings the cost down to ₹5,474 on test and catches 83 of the 157 cancellations (53%). On test, 0.50 came out slightly cheaper, but the gap is under ₹20, about one or two orders, so it is just chance. Changing the threshold after looking at test results would be cheating, so I kept 0.54.
