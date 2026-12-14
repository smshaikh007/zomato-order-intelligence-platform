"""Part A exploratory analysis: merges, group tables, NumPy re-computation, skewness,
correlations and the data-quality table. Everything here runs on the TRAINING set only
(except data_quality_counts, which documents the raw file before cleaning)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config

CORR_CANDIDATES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]


def merge_reference_tables(train_imputed: pd.DataFrame) -> pd.DataFrame:
    """Left-join restaurants and customers, asserting every row finds a match."""
    restaurants = pd.read_csv(config.RESTAURANTS)
    customers = pd.read_csv(config.CUSTOMERS).drop(columns=["city"])  # avoid a duplicate city column
    merged = train_imputed.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
    assert (merged["_merge_restaurant"] != "left_only").all(), "unmatched restaurant_id"
    assert (merged["_merge_customer"] != "left_only").all(), "unmatched customer_id"
    return merged


def city_weather_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["city", "weather"])
        .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
             cancel_rate=("cancelled", "mean"))
        .reset_index()
    )


def pct_over_60_by_city(df: pd.DataFrame) -> pd.Series:
    return df.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100).reindex(config.CITIES)


def numpy_city_stats(eta: np.ndarray, city: np.ndarray, weather: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised (no row loops): % orders over 60 min per city, and 5x3 mean matrix city x weather."""
    cities = np.array(config.CITIES)
    weathers = np.array(config.WEATHERS)
    city_mask = city[:, None] == cities[None, :]                       # (n, 5)
    weather_mask = weather[:, None] == weathers[None, :]               # (n, 3)
    over_60 = (eta > 60)[:, None]                                      # (n, 1)
    pct = (city_mask & over_60).sum(axis=0) / city_mask.sum(axis=0) * 100
    joint = city_mask[:, :, None] & weather_mask[:, None, :]           # (n, 5, 3)
    sums = (joint * eta[:, None, None]).sum(axis=0)
    counts = joint.sum(axis=0)
    return pct, sums / counts


def skewness_table(train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        rows.append((col, stats.skew(train[col]), stats.skew(np.log1p(train[col]))))
    return pd.DataFrame(rows, columns=["column", "skew_raw", "skew_after_log1p"])


def top_correlations(train: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    corr = train[CORR_CANDIDATES + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(k)
    return top.rename("pearson_r").reset_index().rename(columns={"index": "feature"})


def data_quality_counts(raw_dedup: pd.DataFrame) -> pd.DataFrame:
    """Concrete defects found in the de-duplicated raw file, one row per quality dimension."""
    city_ok = raw_dedup["city"].isin(config.CITIES)
    day_first = raw_dedup["order_ts"].astype(str).str.contains("/", regex=False)
    value_text = raw_dedup["order_value_inr"].astype(str).str.contains("INR", regex=False)
    numeric_missing = raw_dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
    weather_na = (raw_dedup["weather"] == "NA").sum()
    items_zero = (raw_dedup["items"] == 0).sum()
    neg_dist = (raw_dedup["distance_km"] < 0).sum()
    return pd.DataFrame(
        [
            ("accuracy", f"items = 0 ({items_zero} rows); distance_km = -1 ({neg_dist} rows)",
             int(((raw_dedup["items"] == 0) | (raw_dedup["distance_km"] < 0)).sum()), "step 4"),
            ("completeness", f"empty numeric cells ({numeric_missing}); weather stored as text NA ({weather_na})",
             int(numeric_missing + weather_na), "step 2 (NA -> missing); imputed after split"),
            ("consistency", f"day-first timestamps ({day_first.sum()}); non-canonical city ({(~city_ok).sum()}); "
                            f"value stored as text ({value_text.sum()})",
             int((day_first | ~city_ok | value_text).sum()), "steps 2 and 3"),
            ("timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future: none found", 0,
             "checked by assertion after step 3"),
        ],
        columns=["dimension", "defect found", "affected rows", "fixed by"],
    )
