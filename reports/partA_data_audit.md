# Part A - Data foundation and statistical audit

All numbers below are produced by `scripts/partA_clean_and_audit.py`. Every statistic after the split (outlier fences, medians, mode, skewness, correlations, group tables and hypothesis tests) is computed on the **training set only**; the test set is only transformed with values learned from training.


## 1. Cleaning-step log

Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load` and `weather`.

| step | rows | missing_cells |
|---|---|---|
| raw | 12400 | 1245 |
| step 1: remove exact duplicates | 12000 | 1200 |
| step 2: standardise strings (city, text NA -> missing) | 12000 | 1440 |
| step 3: correct types (order_value_inr, order_ts) | 12000 | 1440 |
| step 4: remove impossible values (items = 0, distance < 0) | 11960 | 1437 |
| outlier flag added (rows kept, train + test) | 11960 | 1437 |
| imputation (train + test, train-only medians/mode) | 11960 | 0 |

Cleaned row count: **11,960**. All post-cleaning assertions passed (no duplicates, exactly five canonical cities, items >= 1, distance > 0 where present, every timestamp parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59, order value numeric).


## 2. Split, outlier flag and imputation

Stratified 80/20 split on `cancelled`, seed 42: train **9,568** rows (cancel rate 0.0654), test **2,392** rows (cancel rate 0.0656).

IQR fences learned on train: Q1 = 404.0, Q3 = 1066.0, IQR = 662.0, lower = -589.0, upper = 2059.0 INR. Flagged rows are **kept** (needed in Part C).

| set | rows | is_value_outlier = 1 |
|---|---|---|
| train | 9568 | 124 |
| test | 2392 | 30 |

Imputation values (learned on train only, applied to both sets):

| column | fill value |
|---|---|
| distance_km | 3.5600 |
| prep_time_min | 18.2000 |
| rider_load | 2.0000 |
| weather | clear |

Missing values after imputation: train = 0, test = 0. `data/train.csv` and `data/test.csv` keep their missing values so that Part B pipelines impute inside cross-validation.


## 3. Merge and group tables (imputed training set)

Left joins with indicators `_merge_restaurant` and `_merge_customer`; customers.city dropped before the join. Unmatched rows: restaurant = 0, customer = 0.


### Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |


### Percentage of orders with delivery_time_min > 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.285 |
| Mumbai | 30.109 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Pune | 30.020 |


## 4. NumPy exercise

Boolean masks of shape (n, 5) for city and (n, 3) for weather are combined by broadcasting into (n, 5, 3); sums and counts along axis 0 give the matrix with no Python loop over rows.

| index | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Pune | 51.621 | 57.215 | 67.694 |

Maximum absolute difference vs pandas: per-city percentage **0.00e+00**, 5x3 matrix **1.07e-13** (both < 1e-6).


## 5. Exploratory analysis (training set)


### Skewness before and after log1p

| column | skew_raw | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.576 | 0.674 |


### Three features most correlated with delivery_time_min

| feature | pearson_r |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |


### Data-quality table (raw file after de-duplication)

| dimension | defect found | affected rows | fixed by |
|---|---|---|---|
| accuracy | items = 0 (25 rows); distance_km = -1 (15 rows) | 40 | step 4 |
| completeness | empty numeric cells (1200); weather stored as text NA (240) | 1440 | step 2 (NA -> missing); imputed after split |
| consistency | day-first timestamps (2400); non-canonical city (1438); value stored as text (1200) | 4408 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: none found | 0 | checked by assertion after step 3 |


## 6. Hypothesis tests (imputed training set, alpha = 0.05)


### Test 1 - delivery time, clear vs rain

H0: delivery times in clear and rainy weather come from the same distribution (equal central tendency). H1: they differ.

| group | n | Shapiro W | Shapiro p | mean | median |
|---|---|---|---|---|---|
| clear | 500 | 0.9658 | 2.17e-09 | 51.4968 | 48.5000 |
| rain | 500 | 0.9823 | 9.23e-06 | 58.2768 | 56.7500 |

Normality: at least one sample rejects normality (Shapiro p < 0.05), so the **Mann-Whitney U test** is used. Statistic = 89128.500, p-value = 4e-15.

Decision: p = 4e-15 < 0.05, so we reject H0: rain measurably slows deliveries, so the ETA must account for weather.


### Test 2 - delivery time across the five cities

H0: delivery time has the same distribution in all five cities. H1: at least one city differs. Because test 1 rejected normality, the **Kruskal-Wallis H test** is used.

| city | mean delivery_time_min |
|---|---|
| Bengaluru | 54.114 |
| Mumbai | 54.000 |
| Delhi | 53.734 |
| Hyderabad | 53.510 |
| Pune | 54.169 |

Statistic = 2.994, p-value = 0.559. Decision: p = 0.559 >= 0.05, so we fail to reject H0: city alone does not shift delivery time, so one national ETA model is adequate and city need not drive separate models.


### Test 3 - payment_mode vs cancelled (chi-square test of independence)

H0: payment mode and cancellation are independent. H1: they are associated.

Observed frequencies:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under H0:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1,810.3 | 126.7 |
| cod | 1,701.9 | 119.1 |
| upi | 4,577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

Chi-square = 182.225, dof = 3, p-value = 2.92e-39. Decision: p = 2.92e-39 < 0.05, so we reject H0: cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal.

A significant association does not prove causation: customers who choose cash on delivery may differ in other ways (basket size, distance, intent) that themselves drive cancellation, and the data are observational, not an experiment.


### Test 4 - 95% confidence interval of mean delivery_time_min

x-bar = 53.917, s = 14.557, n = 9,568; 95% CI = x-bar +/- 1.96 s / sqrt(n) = **[53.625, 54.208] minutes**.

Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain the true mean delivery time; it is not a 95% probability statement about this particular interval, nor a range for individual orders.

Type I error for test 1: concluding that rain changes delivery time when it really does not (and padding ETAs for nothing). Type II error for test 1: concluding rain makes no difference when it really does (and showing customers over-optimistic ETAs in rain).


## Author's summary

In the raw data I found around 400 orders that were there twice, some columns with empty values, and 124 values that looked very strange compared to the rest. I fixed this by removing the duplicate rows (12,400 rows went down to 12,000) and 40 impossible rows where items were 0 or distance was negative (leaving 11,960), filling the empty values using only numbers from the train data, and flagging the 124 outliers instead of deleting them. This matters because duplicates would make the model count the same order twice, filling from test data would leak information the model should not see, and keeping the outliers flagged means we don't lose real orders that just look unusual.
