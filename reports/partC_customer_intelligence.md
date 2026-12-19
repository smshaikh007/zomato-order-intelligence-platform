# Part C - Customer segmentation, anomaly detection and recommendation


## 1. Segmentation (K-Means, 10 initialisations, seed 42)

Features standardised (z-scores): monthly_orders, avg_order_value_inr, promo_share, late_night_share. Dunn index computed from its definition: minimum distance between points in different clusters divided by the maximum distance between two points in the same cluster (higher is better).

| K | WCSS | Dunn index |
|---|---|---|
| 2 | 3,587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Elbow (largest bend in WCSS, second difference): **K = 3**. Highest Dunn index: **K = 3**. Chosen **K = 3**: both criteria agree - WCSS falls steeply up to this K and flattens afterwards, and the clusters are best separated relative to their spread here.


## 2. Segment profiles (unscaled means)

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | business name | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Late-night premium spenders | Partner with late-opening premium restaurants and guarantee night-time rider coverage 22:00-01:00. |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Occasional budget orderers | Re-engagement push: a free-delivery coupon on a second order within 14 days to build habit. |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Frequent deal seekers | Move them from blanket discounts to a loyalty/Gold subscription that rewards frequency instead of per-order promos. |


### PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of explained-variance ratios = 1.000000. Components needed for 95 percent of the variance: **3**.

Cluster centroids in the first two principal components:

| segment | PC1 | PC2 |
|---|---|---|
| 0 - Late-night premium spenders | 1.434 | 2.230 |
| 1 - Occasional budget orderers | -1.511 | 0.040 |
| 2 - Frequent deal seekers | 1.270 | -1.270 |

Limitation: with only four features PCA barely compresses anything (several components are needed for 95 percent), and each component mixes all four behaviours, so the axes have no clean business meaning. PCA is also linear and variance-driven, so it can hide segment differences that lie in low-variance directions.


## 3. Anomaly detection (cleaned train + test orders)

11,960 cleaned orders; missing numeric values imputed with the median. 120 of the 120 injected anomalies survive cleaning (the others were removed with impossible rows) and are the ground truth here.

| method | flagged | true_positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score \|z\| > 3 (order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (5 features, contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |


## 4. Sensitivity of the isolation forest

| contamination | flagged | true_positives | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment choice.** We would deploy the **z-score |z| > 3**: it has the best F1 in our table (1.000; isolation
forest 0.975) and is the simplest to explain. A z-score rule fails when data are strongly skewed, so mean and SD do not
describe the bulk, and when many extreme values inflate the mean and SD (masking), pushing true outliers below |z| = 3. Both
conditions are present here - skewness of order_value_inr is 10.58 and the SD is inflated to INR 2,721 against a median of
INR 710 - but these anomalies are so extreme and rare that masking does not hide them (recall
100%). If anomalies became milder or more frequent, we would switch to the isolation forest.


## 5. Item-based collaborative filtering

19,694 ratings from 2,996 users on 80 restaurants. Sparsity = 1 - ratings / (3,000 x 80) = **0.9179** (over observed users only: 0.9178).

Hold-out: 20 percent of ratings at random (seed 42). User means and item-item cosine similarities (mean-centred columns, unrated = 0) are fitted on the 80 percent training ratings only. Neighbour rule: among restaurants the user rated with similarity > 0 to the target, keep the 10 most similar (ties -> smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); no positive neighbour -> user mean; unknown user -> global training mean.

| predictor | test RMSE |
|---|---|
| global-mean predictor | 1.1751 |
| item-based CF | 1.0055 |

The item-based predictor is **lower** (1.005 vs 1.175). Even at 91.8% sparsity each user still has about 5.3 training ratings, and restaurants share hidden cuisine-taste structure, so the few co-ratings that exist carry real signal; the user mean alone already removes a large part of the error that the global mean ignores.

Top-5 recommendations after refitting on all ratings (already-rated restaurants excluded; sorted by predicted rating rounded to 6 decimals, ties -> smaller restaurant_id):

| user_id | ratings | user mean | top-5 restaurants | predicted ratings |
|---|---|---|---|---|
| 1 | 7 | 2.1430 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 3.0000 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 2.6670 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |


## Author's summary

I found 3 customer segments using K-Means with K = 3, since both the elbow method and the Dunn index pointed to 3. Late-night premium spenders (338 customers, 5.1 orders a month, ₹647 average order, 40% of orders at night), occasional budget orderers (842 customers, 3.1 orders a month, ₹281 average order) and frequent deal seekers (620 customers, 9 orders a month, ₹421 average order, 45% of orders using a promo). For the business, the late-night group should get premium restaurants and guaranteed riders between 10 PM and 1 AM. Occasional orderers could get a free-delivery coupon for a second order within 14 days to build a habit. Deal seekers should be moved from per-order discounts to a loyalty or Gold subscription. For anomalies, Z-score caught all 120 injected odd orders with zero false alerts (F1 = 1.0), Isolation Forest was close behind (F1 = 0.975), and IQR flagged 156 orders, 36 of them wrong (F1 = 0.87). The item-based recommender also beat simply predicting the average (error 1.006 vs 1.175), even though 92% of the data was empty.
