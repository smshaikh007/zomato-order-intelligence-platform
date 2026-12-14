"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}  # excluded by the Part B leakage register, still monitored as an input
EMPTY_BIN = 1e-4


def _shares(counts: np.ndarray) -> np.ndarray:
    shares = counts / counts.sum()
    return np.where(shares == 0, EMPTY_BIN, shares)


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> tuple[float, int]:
    """PSI with edges at the reference deciles; duplicate edges dropped. Returns (psi, bins actually used)."""
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = max(len(edges) - 1, 1)
    if n_bins == 1:
        return 0.0, 1  # a single bin holds 100% of both samples -> PSI = 0 by definition
    inner = edges[1:-1]
    e = np.bincount(np.searchsorted(inner, ref, side="left"), minlength=n_bins)
    a = np.bincount(np.searchsorted(inner, cur, side="left"), minlength=n_bins)
    return _psi(_shares(e), _shares(a)), n_bins


def psi_weather(ref: pd.Series, cur: pd.Series) -> float:
    cats = config.WEATHERS + ["missing"]
    e = ref.fillna("missing").value_counts().reindex(cats, fill_value=0).to_numpy()
    a = cur.fillna("missing").value_counts().reindex(cats, fill_value=0).to_numpy()
    return _psi(_shares(e), _shares(a))


def status(psi: float) -> str:
    return "no drift" if psi < 0.1 else "monitor" if psi <= 0.2 else "significant drift"


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_INPUTS:
        ks = ks_2samp(ref[col].dropna(), cur[col].dropna())
        psi, n_bins = psi_numeric(ref[col], cur[col])
        rows.append((col, "not a model feature" if col in NOT_MODEL_FEATURES else "model feature", n_bins,
                     float(ks.statistic), float(ks.pvalue), psi, status(psi)))
    psi_w = psi_weather(ref["weather"], cur["weather"])
    rows.append(("weather (clear/rain/heavy_rain/missing)", "model feature", 4, np.nan, np.nan, psi_w, status(psi_w)))
    return pd.DataFrame(rows, columns=["feature", "role", "bins used", "KS statistic", "KS p-value", "PSI", "status"])


def shifted_copy(test: pd.DataFrame, seed: int = config.SEED) -> tuple[pd.DataFrame, int]:
    """distance_km + 4; relabel random non-heavy_rain rows (incl. missing) until heavy_rain = 25% of rows."""
    out = test.copy()
    out["distance_km"] = out["distance_km"] + 4
    target = int(round(0.25 * len(out)))
    current = int((out["weather"] == "heavy_rain").sum())
    pool = out.index[out["weather"] != "heavy_rain"].to_numpy()  # NaN != "heavy_rain" -> missing rows included
    n_relabel = max(target - current, 0)
    chosen = np.random.default_rng(seed).choice(pool, n_relabel, replace=False)
    out.loc[chosen, "weather"] = "heavy_rain"
    assert int((out["weather"] == "heavy_rain").sum()) == target
    return out, n_relabel
