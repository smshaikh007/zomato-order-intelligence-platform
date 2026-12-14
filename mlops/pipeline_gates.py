"""Release gates: data quality, model quality and output sanity. Exit status 1 if any gate fails.

Run:  PYTHONPATH=. python -m mlops.pipeline_gates [--train data/train.csv] [--min-minority-share 0.05]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config, features as F, modeling as M


@dataclass
class GateResult:
    name: str
    passed: bool = True
    reasons: list[str] = field(default_factory=list)

    def check(self, condition: bool, ok: str, fail: str) -> None:
        self.reasons.append(("PASS: " + ok) if condition else ("FAIL: " + fail))
        self.passed &= bool(condition)


def data_quality_gate(train: pd.DataFrame, cancel_pipe, min_minority_share: float) -> GateResult:
    g = GateResult("data-quality")
    feats = F.build_features(train, cancel_pipe.named_steps["features"].kw_args["freq_counts"])
    X = np.asarray(cancel_pipe.named_steps["prep"].transform(feats))
    expected = len(cancel_pipe.named_steps["prep"].get_feature_names_out())
    g.check(not np.isnan(X).any(), "no missing values after the pipeline's imputation", f"{int(np.isnan(X).sum())} missing values after imputation")
    g.check(feats.shape[1] == len(F.FEATURES) and X.shape[1] == expected,
            f"feature count = {feats.shape[1]} raw / {X.shape[1]} encoded as expected",
            f"feature count {feats.shape[1]}/{X.shape[1]} != expected {len(F.FEATURES)}/{expected}")
    labels = set(train[config.CANCEL_TARGET].dropna().unique())
    g.check(labels <= {0, 1} and len(labels) == 2, "target cancelled is binary {0, 1}", f"target values {sorted(labels)}")
    constant = [c for c in F.FEATURES if feats[c].nunique(dropna=True) <= 1]
    g.check(not constant, "no constant feature", f"constant feature(s): {constant}")
    share = float(train[config.CANCEL_TARGET].value_counts(normalize=True).min())
    g.check(share >= min_minority_share, f"minority-class share {share:.3f} >= {min_minority_share}",
            f"minority-class share {share:.3f} < {min_minority_share}")
    return g


def model_gate(test: pd.DataFrame, eta_pipe, cancel_pipe) -> GateResult:
    g = GateResult("model")
    eta_meta = json.load(open(config.MODELS_DIR / "eta_meta.json"))
    rmse = M.rmse(test[config.ETA_TARGET], eta_pipe.predict(test))
    limit = 0.7 * eta_meta["baseline_test_rmse"]
    g.check(rmse <= limit, f"ETA test RMSE {rmse:.3f} <= 70% of baseline ({limit:.3f})", f"ETA test RMSE {rmse:.3f} > {limit:.3f}")
    prob = cancel_pipe.predict_proba(test)[:, 1]
    g.check(not np.isnan(prob).any(), "cancel probabilities contain no NaN", "NaN in cancel probabilities")
    pr_auc = average_precision_score(test[config.CANCEL_TARGET], np.nan_to_num(prob))
    pos = test[config.CANCEL_TARGET].mean()
    g.check(pr_auc >= 2 * pos, f"cancel PR-AUC {pr_auc:.4f} >= 2 x positive rate ({2 * pos:.4f})",
            f"cancel PR-AUC {pr_auc:.4f} < 2 x positive rate ({2 * pos:.4f})")
    return g


def output_gate(test: pd.DataFrame, eta_pipe, cancel_pipe, threshold: float) -> GateResult:
    g = GateResult("output")
    labels = (cancel_pipe.predict_proba(test)[:, 1] >= threshold).astype(int)
    g.check(set(np.unique(labels)) <= {0, 1}, "cancel-risk labels are only 0 or 1", f"labels {np.unique(labels)}")
    eta = eta_pipe.predict(test)
    g.check(bool((eta > 0).all()), f"all ETA predictions positive (min {eta.min():.2f})", f"{int((eta <= 0).sum())} non-positive ETA predictions")
    return g


def run_gates(train_path: str, min_minority_share: float) -> list[GateResult]:
    train = pd.read_csv(train_path)
    test = pd.read_csv(config.TEST)
    eta_pipe, cancel_pipe = joblib.load(config.ETA_PIPELINE), joblib.load(config.CANCEL_PIPELINE)
    threshold = json.load(open(config.CANCEL_THRESHOLD))["threshold"]
    return [data_quality_gate(train, cancel_pipe, min_minority_share), model_gate(test, eta_pipe, cancel_pipe),
            output_gate(test, eta_pipe, cancel_pipe, threshold)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Release gates")
    parser.add_argument("--train", default=str(config.TRAIN))
    parser.add_argument("--min-minority-share", type=float, default=0.05,
                        help="configurable: a naturally rare event may justify a lower floor")
    args = parser.parse_args(argv)
    results = run_gates(args.train, args.min_minority_share)
    for r in results:
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.name} gate")
        for reason in r.reasons:
            print(f"    {reason}")
    ok = all(r.passed for r in results)
    print("ALL GATES PASSED" if ok else "RELEASE BLOCKED: at least one gate failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
