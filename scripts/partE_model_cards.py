"""Part E: generate docs/model_card_eta.md and docs/model_card_cancel_risk.md from the saved models.

Run:  PYTHONPATH=. python scripts/partE_model_cards.py
Every metric is recomputed here from models/ and data/test.csv, so the cards cannot drift from the artefacts.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src import config, features as F, modeling as M
from src.reporting import Report, sha256_file


def eta_card(test: pd.DataFrame, train: pd.DataFrame) -> None:
    pipe = joblib.load(config.ETA_PIPELINE)
    meta = json.load(open(config.MODELS_DIR / "eta_meta.json"))
    pred = pipe.predict(test)
    overall = M.regression_metrics(test[config.ETA_TARGET], pred)
    seg = test.assign(err=test[config.ETA_TARGET] - pred)
    seg["band"] = pd.cut(seg.distance_km, F.DISTANCE_BINS, labels=F.DISTANCE_LABELS, right=False).astype(object).fillna("distance missing")
    by_city = seg.groupby("city")["err"].apply(lambda e: np.sqrt((e ** 2).mean())).rename("RMSE (min)").reset_index()
    by_band = seg.groupby("band")["err"].apply(lambda e: np.sqrt((e ** 2).mean())).rename("RMSE (min)").reset_index()
    rep = Report("Model card - Delivery-time (ETA) model")
    rep.h2("Model details")
    rep.text(f"Version `{config.ETA_MODEL_VERSION}`; `{meta['model']}` regression inside a scikit-learn pipeline whose first step is "
             f"`build_features`; file `models/eta_pipeline.joblib`, SHA-256 `{sha256_file(config.ETA_PIPELINE)}`. Owner: Order Intelligence team.")
    rep.h2("Intended use")
    rep.text("Show customers an estimated delivery time at checkout and inside order tracking. Not intended for rider pay, rider "
             "performance management or any decision about an individual rider or customer.")
    rep.h2("Training data")
    rep.text(f"{len(train):,} synthetic orders (data/train.csv, January-April 2026, five cities) after the Part A cleaning; "
             "missing inputs imputed inside the pipeline with training-set statistics. Leak-free inputs only (see the leakage register "
             "in reports/partB_eta_model.md): actual prep time is excluded, restaurant average prep time is used.")
    rep.h2("Metrics (held-out test set)")
    rep.table(pd.DataFrame([("RMSE (min)", overall["rmse"]), ("MAE (min)", overall["mae"]), ("R2", overall["r2"]),
                            ("mean baseline RMSE (min)", meta["baseline_test_rmse"])], columns=["metric", "value"]), digits=3)
    rep.text("By city:")
    rep.table(by_city, digits=3)
    rep.text("By distance band (short < 3 km, medium 3-7 km, long >= 7 km):")
    rep.table(by_band, digits=3)
    rep.h2("Limitations")
    rep.text("Errors grow with distance and are largest when distance is missing at request time; the model has no live traffic or "
             "actual kitchen-time signal; trained on 4 months of synthetic data, so seasonality (monsoon, festivals) is not covered.")
    rep.h2("Ethical considerations")
    rep.text("An over-optimistic ETA shifts frustration onto riders and support staff; show a range for long trips. City-level error "
             "differences should be monitored so that no city systematically receives worse estimates. No personal data is used as input.")
    rep.write(config.DOCS_DIR / "model_card_eta.md")


def cancel_card(test: pd.DataFrame, train: pd.DataFrame) -> None:
    pipe = joblib.load(config.CANCEL_PIPELINE)
    meta = json.load(open(config.CANCEL_THRESHOLD))
    prob = pipe.predict_proba(test)[:, 1]
    y = test[config.CANCEL_TARGET].to_numpy()
    overall = M.classification_at(y, prob, meta["threshold"])
    rows = []
    for city, idx in test.groupby("city").groups.items():
        m = M.classification_at(y[test.index.get_indexer(idx)], prob[test.index.get_indexer(idx)], meta["threshold"])
        rows.append((city, m["pr_auc"], m["recall"], m["precision"], m["cost_per_1000"]))
    rep = Report("Model card - Cancellation-risk model")
    rep.h2("Model details")
    rep.text(f"Version `{config.CANCEL_MODEL_VERSION}`; {meta['model']} inside a scikit-learn pipeline starting with `build_features`; "
             f"decision threshold {meta['threshold']:.2f} chosen by business cost (INR 120 per missed cancellation, INR 15 per unnecessary "
             f"confirmation) on training out-of-fold probabilities. File `models/cancel_pipeline.joblib`, SHA-256 "
             f"`{sha256_file(config.CANCEL_PIPELINE)}`.")
    rep.h2("Intended use")
    rep.text("Rank orders at placement time so operations can send a proactive confirmation or, for the highest band, a human call. "
             "Not for refusing service, changing prices, or any automated action against a customer.")
    rep.h2("Training data")
    rep.text(f"{len(train):,} synthetic orders with a {train[config.CANCEL_TARGET].mean():.1%} cancellation rate; post-outcome columns "
             "(refund_issued, delivery_time_min) excluded after a demonstrated leak (ROC-AUC near 1.0 with them).")
    rep.h2("Metrics (held-out test set, at the chosen threshold)")
    rep.table(pd.DataFrame([("PR-AUC", overall["pr_auc"]), ("no-skill PR-AUC (positive rate)", y.mean()), ("recall", overall["recall"]),
                            ("precision", overall["precision"]), ("cost INR per 1,000 orders", overall["cost_per_1000"])],
                           columns=["metric", "value"]), digits=4)
    rep.text("By city:")
    rep.table(pd.DataFrame(rows, columns=["city", "PR-AUC", "recall", "precision", "cost per 1,000"]), digits=4)
    rep.h2("Limitations")
    rep.text("PR-AUC around 0.3 means most flags are false alarms - acceptable only because a confirmation is cheap. Scores are not "
             "calibrated probabilities (class weighting shifts them up). Few positives per city make per-city metrics noisy.")
    rep.h2("Ethical considerations")
    rep.text("Payment mode (cash on delivery) is a strong driver; it can correlate with income or banking access, so flags must only "
             "trigger supportive contact, never refusal of cash orders. Per-city fairness is reviewed in "
             "reports/partE_serving_and_responsible_ai.md; a human reviews every high-risk band.")
    rep.write(config.DOCS_DIR / "model_card_cancel_risk.md")


def main() -> None:
    train, test = F.load_split()
    eta_card(test, train)
    cancel_card(test, train)
    print("[E] model cards written to docs/model_card_eta.md and docs/model_card_cancel_risk.md")


if __name__ == "__main__":
    main()
