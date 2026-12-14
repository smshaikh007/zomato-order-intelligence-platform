"""Part B feature engineering - the ONE code path from raw order rows to model inputs.

`build_features(df, freq_counts)` is the first step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}); the training-set
restaurant counts therefore travel inside the pickled pipeline and are never recomputed
from new data. The API (Part E) feeds raw request rows into the same pipelines.

Leakage / availability decisions (see the leakage register in reports/partB_eta_model.md):
  * excluded: order_id, customer_id (identifiers), cancelled, refund_issued (outcomes),
    delivery_time_min (ETA target; also unknown at order time for the cancel model),
    is_value_outlier (audit flag), prep_time_min (actual kitchen time, only known after cooking;
    the restaurant's avg_prep_min is used as the order-time proxy).
  * kept: rider_load (dispatch system state, known when the estimate is shown).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config

# Raw request columns the pipelines need (what the API accepts).
RAW_INPUT_COLUMNS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr",
                     "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]

NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
                    "rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "is_peak",
                    "restaurant_freq", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DISTANCE_BINS = [0, 3, 7, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]

LEAKAGE_REGISTER = [
    ("order_id", "excluded", "Row identifier; carries no causal signal and would let a model memorise rows."),
    ("customer_id", "excluded", "Personal identifier; high-cardinality, privacy risk, no generalisable signal."),
    ("restaurant_id", "transformed", "Not used raw; frequency-encoded (training counts) and joined to restaurant attributes."),
    ("delivery_time_min", "excluded (target)", "ETA target; for the cancel model it is only known after delivery (leak)."),
    ("cancelled", "excluded", "Outcome recorded after the order; target of the cancel model, leak for ETA."),
    ("refund_issued", "excluded", "Recorded after the outcome; equals 1 for every cancelled order (direct leak)."),
    ("is_value_outlier", "excluded", "Audit flag from Part A, not a business input."),
    ("prep_time_min", "excluded", "Actual kitchen time, only known after the food is ready; restaurant avg_prep_min is used instead."),
    ("rider_load", "kept", "Orders already assigned to the rider is dispatch-system state known when the estimate is shown and at order time."),
    ("order_ts", "transformed", "Used only through hour, sin/cos hour and peak flag, all known at order time."),
]


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    return pd.read_csv(config.RESTAURANTS)


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Turn raw order rows into the model feature table (no target, no leaky columns)."""
    out = df[RAW_INPUT_COLUMNS].copy()
    out = out.merge(_restaurants(), on="restaurant_id", how="left")
    ts = pd.to_datetime(out["order_ts"], format="%Y-%m-%d %H:%M")
    hour = ts.dt.hour
    out["is_peak"] = hour.between(*config.PEAK_HOURS).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    rainy = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"] * rainy
    band = pd.cut(out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
    out["distance_band"] = band.astype(object).where(band.notna(), np.nan)
    out["weather"] = out["weather"].astype(object).where(out["weather"].notna(), np.nan)
    return out[FEATURES]


def restaurant_freq_counts(train: pd.DataFrame) -> dict:
    """{restaurant_id: number of training orders}; uses no target."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Impute + scale numerics, impute + one-hot categoricals (drop='first' for linear models)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts: dict, linear: bool, sampler=None):
    """build_features -> preprocessing -> [sampler] -> model. A sampler needs imblearn's Pipeline."""
    steps = [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
    ]
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("sampler", sampler), ("model", model)])
    return Pipeline(steps + [("model", model)])


def eta_validation_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The single ETA validation split used for every val_rmse, the RF comparison and XGB early stopping."""
    return train_test_split(train, test_size=0.2, random_state=config.SEED)


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(config.TRAIN), pd.read_csv(config.TEST)
