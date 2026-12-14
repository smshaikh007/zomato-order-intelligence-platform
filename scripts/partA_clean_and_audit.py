"""Part A: clean, validate, split, flag outliers, impute, explore and test hypotheses.

Run:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import cleaning, config, eda, stats_tests
from src.reporting import Report, md_table

REPORT_PATH = config.REPORTS_DIR / "partA_data_audit.md"


def decide(p: float, reject: str, keep: str) -> str:
    return f"p = {p:.3g} {'<' if p < stats_tests.ALPHA else '>='} 0.05, so {'we reject H0' if p < stats_tests.ALPHA else 'we fail to reject H0'}: {reject if p < stats_tests.ALPHA else keep}"


def main() -> None:
    rep = Report("Part A - Data foundation and statistical audit")
    rep.text("All numbers below are produced by `scripts/partA_clean_and_audit.py`. "
             "Every statistic after the split (outlier fences, medians, mode, skewness, correlations, "
             "group tables and hypothesis tests) is computed on the **training set only**; the test set "
             "is only transformed with values learned from training.")

    # ---------------- cleaning ----------------
    raw = cleaning.load_raw_orders()
    log = cleaning.CleaningLog()
    clean = cleaning.clean_orders(raw, log)
    log.record("outlier flag added (rows kept, train + test)", clean)  # flagging removes nothing
    cleaning.validate_clean(clean)
    print(f"[A] cleaned rows: {len(clean)} (all assertions passed)")

    # ---------------- split, flag, impute ----------------
    train, test = cleaning.split_train_test(clean)
    train, test, fences = cleaning.flag_outliers(train, test)
    train_i, test_i, impute_values = cleaning.impute_train_test(train, test)
    log.rows.append(("imputation (train + test, train-only medians/mode)", len(train_i) + len(test_i),
                     cleaning.missing_cells(train_i) + cleaning.missing_cells(test_i)))
    for frame, path in [(train, config.TRAIN), (test, config.TEST), (train_i, config.TRAIN_IMPUTED), (test_i, config.TEST_IMPUTED)]:
        cleaning.save_csv(frame, path)
    print(f"[A] train {len(train)} rows / test {len(test)} rows | outliers flagged train={train.is_value_outlier.sum()} test={test.is_value_outlier.sum()}")

    rep.h2("1. Cleaning-step log")
    rep.text("Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load` and `weather`.")
    rep.table(log.to_frame())
    rep.text(f"Cleaned row count: **{len(clean):,}**. All post-cleaning assertions passed (no duplicates, "
             "exactly five canonical cities, items >= 1, distance > 0 where present, every timestamp parsed "
             "and inside 2026-01-01 00:00 to 2026-04-30 23:59, order value numeric).")

    rep.h2("2. Split, outlier flag and imputation")
    rep.text(f"Stratified 80/20 split on `cancelled`, seed 42: train **{len(train):,}** rows "
             f"(cancel rate {train.cancelled.mean():.4f}), test **{len(test):,}** rows (cancel rate {test.cancelled.mean():.4f}).")
    rep.text(f"IQR fences learned on train: Q1 = {fences['q1']:.1f}, Q3 = {fences['q3']:.1f}, IQR = {fences['iqr']:.1f}, "
             f"lower = {fences['low']:.1f}, upper = {fences['high']:.1f} INR. Flagged rows are **kept** (needed in Part C).")
    rep.table(pd.DataFrame([("train", len(train), int(train.is_value_outlier.sum())),
                            ("test", len(test), int(test.is_value_outlier.sum()))],
                           columns=["set", "rows", "is_value_outlier = 1"]))
    rep.text("Imputation values (learned on train only, applied to both sets):")
    rep.table(pd.DataFrame(list(impute_values.items()), columns=["column", "fill value"]))
    rep.text(f"Missing values after imputation: train = {int(train_i.isna().sum().sum())}, test = {int(test_i.isna().sum().sum())}. "
             "`data/train.csv` and `data/test.csv` keep their missing values so that Part B pipelines impute inside cross-validation.")

    # ---------------- merge + group tables ----------------
    merged = eda.merge_reference_tables(train_i)
    cw = eda.city_weather_table(merged)
    pct = eda.pct_over_60_by_city(merged)
    rep.h2("3. Merge and group tables (imputed training set)")
    rep.text("Left joins with indicators `_merge_restaurant` and `_merge_customer`; customers.city dropped before the join. "
             f"Unmatched rows: restaurant = {(merged._merge_restaurant == 'left_only').sum()}, "
             f"customer = {(merged._merge_customer == 'left_only').sum()}.")
    rep.h3("Mean delivery time, order count and cancellation rate by city and weather")
    rep.table(cw, digits=3)
    rep.h3("Percentage of orders with delivery_time_min > 60, by city")
    rep.table(pct.rename("pct_over_60").reset_index(), digits=3)

    # ---------------- NumPy re-computation ----------------
    np_pct, np_matrix = eda.numpy_city_stats(train_i["delivery_time_min"].to_numpy(dtype=float),
                                             train_i["city"].to_numpy(), train_i["weather"].to_numpy())
    pd_matrix = cw.pivot(index="city", columns="weather", values="mean_delivery_min").reindex(index=config.CITIES, columns=config.WEATHERS).to_numpy()
    diff_pct = float(np.max(np.abs(np_pct - pct.to_numpy())))
    diff_mat = float(np.max(np.abs(np_matrix - pd_matrix)))
    assert diff_pct < 1e-6 and diff_mat < 1e-6
    print(f"[A] NumPy vs pandas max abs diff: pct={diff_pct:.2e}, matrix={diff_mat:.2e}")
    rep.h2("4. NumPy exercise")
    rep.text("Boolean masks of shape (n, 5) for city and (n, 3) for weather are combined by broadcasting into (n, 5, 3); "
             "sums and counts along axis 0 give the matrix with no Python loop over rows.")
    rep.table(pd.DataFrame(np_matrix, index=config.CITIES, columns=config.WEATHERS), digits=3, index=True)
    rep.text(f"Maximum absolute difference vs pandas: per-city percentage **{diff_pct:.2e}**, 5x3 matrix **{diff_mat:.2e}** (both < 1e-6).")

    # ---------------- EDA ----------------
    rep.h2("5. Exploratory analysis (training set)")
    rep.h3("Skewness before and after log1p")
    rep.table(eda.skewness_table(train_i), digits=3)
    rep.h3("Three features most correlated with delivery_time_min")
    rep.table(eda.top_correlations(train_i), digits=3)
    rep.h3("Data-quality table (raw file after de-duplication)")
    rep.table(eda.data_quality_counts(cleaning.step1_remove_duplicates(raw)))

    # ---------------- hypothesis tests ----------------
    rep.h2("6. Hypothesis tests (imputed training set, alpha = 0.05)")
    t1 = stats_tests.clear_vs_rain(train_i)
    rep.h3("Test 1 - delivery time, clear vs rain")
    rep.text("H0: delivery times in clear and rainy weather come from the same distribution (equal central tendency). "
             "H1: they differ.")
    rep.table(pd.DataFrame([("clear", 500, t1["shapiro_clear_W"], t1["shapiro_clear_p"], t1["mean_clear"], t1["median_clear"]),
                            ("rain", 500, t1["shapiro_rain_W"], t1["shapiro_rain_p"], t1["mean_rain"], t1["median_rain"])],
                           columns=["group", "n", "Shapiro W", "Shapiro p", "mean", "median"]), digits=4)
    rep.text(f"Normality: {'both samples look normal' if t1['both_normal'] else 'at least one sample rejects normality (Shapiro p < 0.05)'}, "
             f"so the **{t1['test']}** is used. Statistic = {t1['statistic']:.3f}, p-value = {t1['p_value']:.3g}.")
    rep.text("Decision: " + decide(t1["p_value"], "rain measurably slows deliveries, so the ETA must account for weather.",
                                  "we have no evidence that rain changes delivery time."))

    t2 = stats_tests.across_cities(train_i, use_anova=t1["both_normal"])
    rep.h3("Test 2 - delivery time across the five cities")
    rep.text("H0: delivery time has the same distribution in all five cities. H1: at least one city differs. "
             f"Because test 1 {'did not reject' if t1['both_normal'] else 'rejected'} normality, the **{t2['test']}** is used.")
    rep.table(pd.DataFrame(list(t2["means"].items()), columns=["city", "mean delivery_time_min"]), digits=3)
    rep.text(f"Statistic = {t2['statistic']:.3f}, p-value = {t2['p_value']:.3g}. Decision: "
             + decide(t2["p_value"], "cities differ, so city-level calibration of the ETA is justified.",
                      "city alone does not shift delivery time, so one national ETA model is adequate and city need not drive separate models."))

    t3 = stats_tests.payment_vs_cancel(train_i)
    rep.h3("Test 3 - payment_mode vs cancelled (chi-square test of independence)")
    rep.text("H0: payment mode and cancellation are independent. H1: they are associated.")
    rep.text("Observed frequencies:")
    rep.table(t3["observed"].rename(columns={0: "not cancelled", 1: "cancelled"}), index=True)
    rep.text("Expected frequencies under H0:")
    rep.table(t3["expected"].rename(columns={0: "not cancelled", 1: "cancelled"}), digits=1, index=True)
    rep.text(f"Chi-square = {t3['statistic']:.3f}, dof = {t3['dof']}, p-value = {t3['p_value']:.3g}. Decision: "
             + decide(t3["p_value"], "cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal.",
                      "no association is detected."))
    rep.text("A significant association does not prove causation: customers who choose cash on delivery may differ in other ways "
             "(basket size, distance, intent) that themselves drive cancellation, and the data are observational, not an experiment.")

    t4 = stats_tests.mean_ci(train_i)
    rep.h3("Test 4 - 95% confidence interval of mean delivery_time_min")
    rep.text(f"x-bar = {t4['mean']:.3f}, s = {t4['std']:.3f}, n = {t4['n']:,}; 95% CI = x-bar +/- 1.96 s / sqrt(n) = "
             f"**[{t4['low']:.3f}, {t4['high']:.3f}] minutes**.")
    rep.text("Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain the true "
             "mean delivery time; it is not a 95% probability statement about this particular interval, nor a range for individual orders.")
    rep.text("Type I error for test 1: concluding that rain changes delivery time when it really does not (and padding ETAs for nothing). "
             "Type II error for test 1: concluding rain makes no difference when it really does (and showing customers over-optimistic ETAs in rain).")

    rep.write(REPORT_PATH)
    print(f"[A] report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
