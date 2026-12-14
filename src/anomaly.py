"""Part C: abnormal-basket detection with three methods, scored against anomaly_truth.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config

IF_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def load_cleaned_orders() -> pd.DataFrame:
    """Cleaned orders (train + test) with missing numeric values imputed by the median."""
    orders = pd.concat([pd.read_csv(config.TRAIN), pd.read_csv(config.TEST)], ignore_index=True)
    orders[IF_FEATURES] = orders[IF_FEATURES].fillna(orders[IF_FEATURES].median())
    return orders


def zscore_flags(values: pd.Series, cut: float = 3.0) -> np.ndarray:
    z = (values - values.mean()) / values.std(ddof=0)
    return (z.abs() > cut).to_numpy()


def iqr_flags(values: pd.Series) -> np.ndarray:
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (~values.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)).to_numpy()


def isolation_flags(orders: pd.DataFrame, contamination: float) -> np.ndarray:
    model = IsolationForest(contamination=contamination, random_state=config.SEED)
    return model.fit_predict(orders[IF_FEATURES]) == -1


def score(flags: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((flags & truth).sum())
    precision = tp / flags.sum() if flags.sum() else 0.0
    recall = tp / truth.sum() if truth.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": int(flags.sum()), "true_positives": tp, "precision": precision, "recall": recall, "F1": f1}
