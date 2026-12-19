"""Part E: monitoring summary, drift, fairness, privacy and human-oversight tables.

Run:  PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes reports/partE_serving_and_responsible_ai.md.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from mlops import drift
from scripts.partE_monitoring import simulate
from src import config
from src.reporting import Report

REPORT_PATH = config.REPORTS_DIR / "partE_serving_and_responsible_ai.md"

PRIVACY = [
    # file, column/key, class, reason
    ("orders.csv", "order_id", "direct identifier", "unique transaction key, links straight to one customer's order"),
    ("orders.csv", "customer_id", "direct identifier", "stable key for one person (pseudonymous, but re-identifies via the customer table)"),
    ("orders.csv", "restaurant_id", "non-identifying", "identifies a business, not a person"),
    ("orders.csv", "order_ts", "quasi-identifier", "exact time narrows down who ordered, especially combined with city/distance"),
    ("orders.csv", "city", "quasi-identifier", "location attribute"),
    ("orders.csv", "items", "non-identifying", "basket size"),
    ("orders.csv", "order_value_inr", "non-identifying", "amount; sensitive financial-ish but not identifying alone"),
    ("orders.csv", "distance_km", "quasi-identifier", "with restaurant_id it constrains the delivery address"),
    ("orders.csv", "prep_time_min", "non-identifying", "kitchen process"),
    ("orders.csv", "rider_load", "non-identifying", "dispatch state"),
    ("orders.csv", "weather", "non-identifying", "environment"),
    ("orders.csv", "payment_mode", "non-identifying", "category only, no instrument number"),
    ("orders.csv", "promo_used", "non-identifying", "flag"),
    ("orders.csv", "delivery_time_min", "non-identifying", "outcome"),
    ("orders.csv", "cancelled", "non-identifying", "outcome"),
    ("orders.csv", "refund_issued", "non-identifying", "outcome"),
    ("restaurants.csv", "restaurant_id", "non-identifying", "business key"),
    ("restaurants.csv", "cuisine", "non-identifying", "business attribute"),
    ("restaurants.csv", "rating", "non-identifying", "business attribute"),
    ("restaurants.csv", "avg_prep_min", "non-identifying", "business attribute"),
    ("restaurants.csv", "price_tier", "non-identifying", "business attribute"),
    ("customers.csv", "customer_id", "direct identifier", "key for one person"),
    ("customers.csv", "city", "quasi-identifier", "location"),
    ("customers.csv", "monthly_orders", "quasi-identifier", "behavioural fingerprint when combined"),
    ("customers.csv", "avg_order_value_inr", "quasi-identifier", "behavioural fingerprint when combined"),
    ("customers.csv", "promo_share", "quasi-identifier", "behavioural fingerprint when combined"),
    ("customers.csv", "late_night_share", "quasi-identifier", "reveals daily routine"),
    ("interactions.csv", "user_id", "direct identifier", "key for one panel user"),
    ("interactions.csv", "restaurant_id", "quasi-identifier", "the set of rated restaurants can single out a user"),
    ("interactions.csv", "rating", "non-identifying", "score"),
    ("tickets.csv", "ticket_id", "direct identifier", "links to the customer who raised it"),
    ("tickets.csv", "text", "quasi-identifier", "free text can contain names, phone numbers or addresses"),
    ("tickets.csv", "category", "non-identifying", "label"),
    ("anomaly_truth.csv", "order_id", "direct identifier", "transaction key"),
    ("help_center.json", "doc_id", "non-identifying", "policy id"),
    ("help_center.json", "text", "non-identifying", "public policy text"),
    ("golden_set.json", "question", "non-identifying", "synthetic question"),
    ("golden_set.json", "expected_doc_id", "non-identifying", "policy id"),
]


def section_monitoring(rep: Report) -> None:
    out = simulate()
    s = out["snapshot"]
    rep.h2("1. Structured logging and metrics")
    rep.text("`mlops/monitoring.py` keeps a **counter** (total predictions, total errors), a **gauge** (share of the last 100 "
             "cancel-risk predictions flagged) and a **latency distribution**. Every prediction appends one JSON line to "
             "`logs/predictions.jsonl` (timestamp, model version, endpoint, prediction, confidence, latency) - never the request body.")
    rep.table(pd.DataFrame([("P50", s["latency_ms"]["p50"]), ("P95", s["latency_ms"]["p95"]), ("P99", s["latency_ms"]["p99"])],
                           columns=["percentile (200 requests)", "latency ms"]), digits=3)
    rep.text(f"Counters: predictions = {s['total_predictions']}, errors = {s['total_errors']}; gauge = {s['cancel_flag_rate_last_100']:.2f}. "
             "P99 matters more than the average because it is the delay the slowest 1 in 100 customers actually experiences at checkout; "
             "an average hides those tail spikes, and at thousands of orders an hour the tail is dozens of customers every hour.")
    rep.code("\n".join(out["sample_lines"]), "json")


def section_drift(rep: Report) -> None:
    train, test = pd.read_csv(config.TRAIN), pd.read_csv(config.TEST)
    shifted, n_relabel = drift.shifted_copy(test)
    t_test, t_shift = drift.drift_table(train, test), drift.drift_table(train, shifted)
    assert (t_test["PSI"] <= 0.2).all(), "unshifted test set shows significant drift"
    assert t_shift.loc[t_shift.feature == "distance_km", "PSI"].iloc[0] > 0.2
    print(f"[E] drift: max PSI test={t_test.PSI.max():.4f}; shifted distance PSI={t_shift.loc[t_shift.feature == 'distance_km', 'PSI'].iloc[0]:.3f}")
    rep.h2("2. Drift detection (reference = data/train.csv)")
    rep.text(f"KS two-sample test and PSI (10 bins at reference quantiles, duplicate edges dropped, 1e-4 for empty bins). Missing values "
             f"ignored for numeric inputs; weather PSI over clear / rain / heavy_rain / missing (missing weather: train "
             f"{int(train.weather.isna().sum())} of {len(train):,}, test {int(test.weather.isna().sum())} of {len(test):,}). "
             "Status: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant drift.")
    rep.h3("(a) test set vs training set")
    rep.table(t_test, digits=4)
    rep.h3(f"(b) shifted test set: distance_km + 4, {n_relabel} rows relabelled heavy_rain (seed 42) to reach 25% = {int(round(0.25 * len(test)))} rows")
    rep.table(t_shift, digits=4)
    rep.text("**Retraining rule.** If any model feature shows PSI > 0.2 for two consecutive weekly checks, or the ETA rolling RMSE on delivered "
             "orders exceeds the release gate, we retrain on the latest 120 days and re-run all release gates before promotion. "
             "PSI between 0.1 and 0.2 opens a monitoring ticket and a manual review of the affected segment, without automatic retraining.")


def section_fairness(rep: Report) -> dict:
    test = pd.read_csv(config.TEST)
    meta = json.load(open(config.CANCEL_THRESHOLD))
    t = meta["threshold"]
    prob = joblib.load(config.CANCEL_PIPELINE).predict_proba(test)[:, 1]
    test = test.assign(prob=prob, flag=(prob >= t).astype(int))
    rows = []
    for city, g in test.groupby("city"):
        pos, neg = g.cancelled == 1, g.cancelled == 0
        rows.append((city, len(g), int(pos.sum()), g.flag.mean(), g.flag[pos].mean(), g.flag[neg].mean(),
                     g.cancelled[g.flag == 1].mean() if g.flag.sum() else np.nan))
    f = pd.DataFrame(rows, columns=["city", "orders", "actual cancellations", "selection rate", "TPR", "FPR", "precision"])
    dpd = f["selection rate"].max() - f["selection rate"].min()
    eod = f["TPR"].max() - f["TPR"].min()
    ratio = f["selection rate"].min() / f["selection rate"].max()
    print(f"[E] fairness: DPD={dpd:.4f} EOD={eod:.4f} selection ratio={ratio:.3f}")
    rep.h2("3. Responsible AI")
    rep.h3("(i) Fairness by city (cancel-risk model at the chosen threshold, test set)")
    rep.table(f, digits=4)
    rep.table(pd.DataFrame([("demographic parity difference (max - min selection rate)", dpd),
                            ("equal-opportunity difference (max - min TPR)", eod),
                            ("selection ratio (min / max selection rate)", ratio)], columns=["measure", "value"]), digits=4)
    # Is the recall (TPR) gap between cities larger than chance? Chi-square on caught vs missed cancellations per city.
    pos = f["actual cancellations"].to_numpy()
    caught = np.rint(f["TPR"].to_numpy() * pos).astype(int)
    _, tpr_p, tpr_dof, _ = chi2_contingency(np.c_[caught, pos - caught])
    rep.text(f"Selection ratio {ratio:.3f} is {'**below 0.80 and is flagged**' if ratio < 0.8 else 'above the 0.80 flag line'}. "
             f"Interpretation: each city has only about {int(pos.mean())} actual cancellations in the test set, so the "
             f"equal-opportunity difference of {eod:.3f} is about {eod * pos.mean():.0f} orders in a typical city; a chi-square test of "
             f"caught versus missed cancellations across cities gives p = {tpr_p:.2f} ({tpr_dof} degrees of freedom), so the recall gap "
             f"is {'statistically significant' if tpr_p < 0.05 else 'not statistically significant'}; city is also not a model input "
             "for any person-level attribute - differences come from the mix of distance, weather and payment mode in each city. "
             "Mitigation: monitor per-city TPR monthly and, if a gap persists, use per-city thresholds that equalise TPR; trade-off: "
             "equalising recall raises the false-positive rate (and confirmation-call cost) in the city whose threshold is lowered.")
    return {"prob": prob, "y": test.cancelled.to_numpy(), "meta": meta}


def section_privacy(rep: Report) -> None:
    rep.h3("(ii) Privacy - classification of every column of every generated file")
    rep.table(pd.DataFrame(PRIVACY, columns=["file", "column / key", "class", "reason"]))
    rep.text("*Pseudonymisation* replaces identifiers with a consistent token that can be re-linked by whoever holds the key or mapping. "
             "*Anonymisation* irreversibly removes the link so that no one, with any additional data, can re-identify the person. "
             "**Decision:** prediction logs store identifiers **not at all** - the API does not even accept customer_id or order_id, and "
             "a log line holds only model version, endpoint, prediction, confidence and latency. Debugging and drift monitoring need "
             "aggregates, not people; if a future use case needs to join logs to orders, a keyed-hash pseudonym of order_id (key held "
             "outside the log store, 90-day retention) is the most we would allow.")


def section_oversight(rep: Report, fair: dict) -> None:
    meta, prob, y = fair["meta"], fair["prob"], fair["y"]
    t_low, t_high = meta["threshold"], meta["human_call_threshold"]
    bands = [("low", f"p < {t_low:.2f}", "no action", prob < t_low, 0.0),
             ("medium", f"{t_low:.2f} <= p < {t_high:.2f}", "proactive confirmation message", (prob >= t_low) & (prob < t_high), config.COST_FP),
             ("high", f"p >= {t_high:.2f}", "human support call", prob >= t_high, config.COST_HUMAN_CALL)]
    rows = []
    for name, rng, action, mask, unit in bands:
        per_1000 = mask.mean() * 1000
        caught = y[mask].sum() / len(y) * 1000
        cost = per_1000 * unit if unit else caught * config.COST_FN
        rows.append((name, rng, action, per_1000, caught, cost,
                     f"contact cost: INR {unit:.0f} per order contacted" if unit
                     else f"missed cancellations: {caught:.1f} x INR {config.COST_FN:.0f}"))
    rep.h3("(iv) Human oversight - cancel-risk bands")
    rep.text(f"Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: {t_low:.2f} is the cost-optimal threshold "
             f"for a INR 15 confirmation, {t_high:.2f} the cost-optimal threshold if the contact is a INR {config.COST_HUMAN_CALL:.0f} human call "
             "(assumed cost). Volumes are measured on the test set and scaled to 1,000 orders.")
    rep.table(pd.DataFrame(rows, columns=["band", "probability", "action", "orders per 1,000", "of which cancel per 1,000",
                                          "expected cost INR per 1,000 orders", "how the cost arises"]), digits=1)
    rep.text("A human reviews every high-band order before any irreversible action; the model never cancels an order on its own.")


def main() -> None:
    rep = Report("Part E - Serving, MLOps, monitoring and responsible AI")
    rep.text("API: `app/main.py` (FastAPI) with `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`; Pydantic "
             "validation in `app/schemas.py`; models loaded once at start-up; both pipelines start with `build_features`. API checks, "
             "Docker evidence and the release-gate runs are in `docs/verification_log.md`. Model cards and decision records are in `docs/`.")
    section_monitoring(rep)
    section_drift(rep)
    fair = section_fairness(rep)
    section_privacy(rep)
    rep.h3("(iii) Documentation")
    rep.text("`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` (decision records and risk register).")
    section_oversight(rep, fair)
    rep.write(REPORT_PATH)
    print(f"[E] report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
