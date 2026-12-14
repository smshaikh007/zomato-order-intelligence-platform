"""Shared modelling utilities: metrics, cross-validation helpers, experiment tracking, artefact saving."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from src import config

LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
               "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_kfold() -> KFold:
    return KFold(n_splits=5, shuffle=True, random_state=config.SEED)


def classification_kfold() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)


def cv_rmse(pipe, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    """Mean and std of RMSE over the shared 5-fold split (fit on folds of the training set only)."""
    res = cross_validate(pipe, X, y, cv=regression_kfold(), scoring="neg_root_mean_squared_error", n_jobs=-1)
    scores = -res["test_score"]
    return float(scores.mean()), float(scores.std())


def val_rmse(pipe, fit_df: pd.DataFrame, val_df: pd.DataFrame, target: str) -> float:
    """Fit a fresh clone on the 80% part of train, score on the ETA validation split."""
    model = clone(pipe).fit(fit_df, fit_df[target])
    return rmse(val_df[target], model.predict(val_df))


def regression_metrics(y_true, y_pred) -> dict:
    return {"rmse": rmse(y_true, y_pred), "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


@dataclass
class ExperimentLog:
    """Collects runs; test metrics are only ever written for the single FINAL row."""

    data_version: str
    rows: list[dict] = field(default_factory=list)

    def add(self, run_id: str, model: str, params: dict, cv_mean: float, cv_std: float,
            val: float, notes: str = "") -> None:
        self.rows.append({"run_id": run_id, "model": model, "data_version": self.data_version,
                          "params_json": json.dumps(params, sort_keys=True, default=str),
                          "cv_rmse_mean": round(cv_mean, 4), "cv_rmse_std": round(cv_std, 4),
                          "val_rmse": round(val, 4), "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes})

    def add_final(self, model: str, params: dict, cv_mean: float, cv_std: float, val: float,
                  test: dict, notes: str) -> None:
        self.add("FINAL", model, params, cv_mean, cv_std, val, notes)
        self.rows[-1].update({"test_rmse": round(test["rmse"], 4), "test_mae": round(test["mae"], 4),
                              "test_r2": round(test["r2"], 4)})

    def save(self, path: Path = config.EXPERIMENT_LOG) -> pd.DataFrame:
        frame = pd.DataFrame(self.rows, columns=LOG_COLUMNS)
        assert (frame["run_id"] == "FINAL").sum() == 1, "exactly one FINAL row required"
        assert frame.loc[frame.run_id != "FINAL", ["test_rmse", "test_mae", "test_r2"]].eq("").all().all()
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, lineterminator="\n")
        return frame


THRESHOLD_GRID = np.round(np.arange(0.05, 0.9501, 0.01), 2)


def cost_per_1000(y_true, prob, threshold: float, cost_fp: float = config.COST_FP) -> float:
    """Expected cost (120 x FN + cost_fp x FP) per order, scaled to INR per 1,000 orders."""
    y_true = np.asarray(y_true)
    flag = np.asarray(prob) >= threshold
    fn = int(((y_true == 1) & ~flag).sum())
    fp = int(((y_true == 0) & flag).sum())
    return (config.COST_FN * fn + cost_fp * fp) / len(y_true) * 1000


def cost_sweep(y_true, prob, cost_fp: float = config.COST_FP) -> pd.DataFrame:
    return pd.DataFrame({"threshold": THRESHOLD_GRID,
                         "cost_per_1000": [cost_per_1000(y_true, prob, t, cost_fp) for t in THRESHOLD_GRID]})


def best_threshold(y_true, prob, cost_fp: float = config.COST_FP) -> float:
    sweep = cost_sweep(y_true, prob, cost_fp)
    return float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])


def classification_at(y_true, prob, threshold: float) -> dict:
    """Confusion cells, precision, recall and cost at one threshold."""
    from sklearn.metrics import average_precision_score
    y_true = np.asarray(y_true)
    flag = (np.asarray(prob) >= threshold).astype(int)
    tp = int(((y_true == 1) & (flag == 1)).sum()); fp = int(((y_true == 0) & (flag == 1)).sum())
    fn = int(((y_true == 1) & (flag == 0)).sum()); tn = int(((y_true == 0) & (flag == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": threshold, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": precision, "recall": recall,
            "pr_auc": float(average_precision_score(y_true, prob)), "cost_per_1000": cost_per_1000(y_true, prob, threshold)}


def save_model(model, path: Path) -> float:
    """Save with compression; return the size in MB and enforce the 25 MB limit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    size_mb = os.path.getsize(path) / 1e6
    assert size_mb < 25, f"{path} is {size_mb:.1f} MB (limit 25 MB)"
    return size_mb
