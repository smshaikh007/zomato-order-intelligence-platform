"""Part A: cleaning, validation, outlier flagging and train-only imputation.

Order of operations (fixed by the brief):
    clean_orders  ->  validate_clean  ->  stratified split  ->  flag_outliers  ->  impute_train_test
Every statistic after the split (fences, medians, mode) is learned from the training set only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
FMT_YEAR_FIRST = "%Y-%m-%d %H:%M"
FMT_DAY_FIRST = "%d/%m/%Y %H:%M"


@dataclass
class CleaningLog:
    """Row count and missing-cell count recorded after every step."""

    rows: list[tuple[str, int, int]] = field(default_factory=list)

    def record(self, step: str, df: pd.DataFrame) -> None:
        self.rows.append((step, len(df), missing_cells(df)))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["step", "rows", "missing_cells"])


def load_raw_orders(path=config.RAW_ORDERS) -> pd.DataFrame:
    """Load orders.csv keeping the text 'NA' as text (cleaning step 2 converts it)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame) -> int:
    """Total missing cells across the four columns the audit tracks."""
    return int(df[MISSING_COLS].isna().sum().sum())


# --------------------------------------------------------------------------- steps
def step1_remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def step2_standardise_strings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace({"NA": np.nan})
    return out


def parse_order_ts(series: pd.Series) -> pd.Series:
    """Parse the two timestamp formats, each with its own explicit format string."""
    text = series.astype(str)
    day_first = text.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed[~day_first] = pd.to_datetime(text[~day_first], format=FMT_YEAR_FIRST)
    parsed[day_first] = pd.to_datetime(text[day_first], format=FMT_DAY_FIRST)
    return parsed


def parse_order_value(series: pd.Series) -> pd.Series:
    """Convert values such as 'INR 1,240' (or plain numbers) to float."""
    cleaned = series.astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def step3_correct_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["order_value_inr"] = parse_order_value(out["order_value_inr"])
    out["order_ts"] = parse_order_ts(out["order_ts"])
    return out


def step4_remove_impossible(df: pd.DataFrame) -> pd.DataFrame:
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)  # NaN distance is not impossible
    return df.loc[~impossible].reset_index(drop=True)


def clean_orders(df: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    """Apply cleaning steps 1-4 in order, recording rows and missing cells after each."""
    log = log if log is not None else CleaningLog()
    log.record("raw", df)
    df = step1_remove_duplicates(df)
    log.record("step 1: remove exact duplicates", df)
    df = step2_standardise_strings(df)
    log.record("step 2: standardise strings (city, text NA -> missing)", df)
    df = step3_correct_types(df)
    log.record("step 3: correct types (order_value_inr, order_ts)", df)
    df = step4_remove_impossible(df)
    log.record("step 4: remove impossible values (items = 0, distance < 0)", df)
    return df


# --------------------------------------------------------------------------- checks
def validate_clean(df: pd.DataFrame) -> None:
    """Fail loudly if the cleaned table breaks any invariant."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(config.CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].between(pd.Timestamp(config.TS_MIN), pd.Timestamp(config.TS_MAX)).all(), "timestamp out of window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


# --------------------------------------------------------------------------- split / flag / impute
def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split, stratified on the cancellation label, seed 42."""
    train, test = train_test_split(df, test_size=0.2, random_state=config.SEED, stratify=df[config.CANCEL_TARGET])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add is_value_outlier using IQR fences learned on the training set. Rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for frame in (train, test):
        frame["is_value_outlier"] = (~frame["order_value_inr"].between(low, high)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "low": low, "high": high}


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Median (numeric) and mode (weather) learned on train only, applied to both sets."""
    values = {col: float(train[col].median()) for col in NUMERIC_IMPUTE_COLS}
    values["weather"] = train["weather"].mode().iloc[0]
    train_i, test_i = train.fillna(values), test.fillna(values)
    assert train_i[MISSING_COLS].isna().sum().sum() == 0
    assert test_i[MISSING_COLS].isna().sum().sum() == 0
    assert train_i.isna().sum().sum() == 0 and test_i.isna().sum().sum() == 0
    return train_i, test_i, values


def save_csv(df: pd.DataFrame, path) -> None:
    """Write a CSV with ISO timestamps and LF line endings (byte-stable across OSes)."""
    out = df.copy()
    if "order_ts" in out and pd.api.types.is_datetime64_any_dtype(out["order_ts"]):
        out["order_ts"] = out["order_ts"].dt.strftime(FMT_YEAR_FIRST)
    out.to_csv(path, index=False, lineterminator="\n")
