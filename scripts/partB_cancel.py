"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run:  PYTHONPATH=. python scripts/partB_cancel.py
Model choice and threshold use stratified 5-fold CV / out-of-fold predictions on the training set only;
the test set is used for reporting. Writes models/cancel_pipeline.joblib, models/cancel_threshold.json,
reports/partB_cancel_risk.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src import config, features as F, modeling as M
from src.reporting import Report, sha256_file

TARGET = config.CANCEL_TARGET
REPORT_PATH = config.REPORTS_DIR / "partB_cancel_risk.md"
LEAKY = ["refund_issued", "delivery_time_min"]


def leaky_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Leak-free features plus the two post-outcome columns - used ONLY for the leakage demonstration."""
    return pd.concat([F.build_features(df, freq_counts).reset_index(drop=True), df[LEAKY].reset_index(drop=True)], axis=1)


def plain_feature(name: str, order: pd.Series) -> str:
    """Translate an encoded feature name into words an operations manager understands."""
    kind, feat = name.split("__", 1)
    if kind == "cat":
        col, _, value = next((c, "_", feat[len(c) + 1:]) for c in F.CATEGORICAL_FEATURES if feat.startswith(c + "_"))
        actual = order.get(col, None)
        is_value = str(actual) == value
        return f"{col.replace('_', ' ')} {'is' if is_value else 'is not'} {value.replace('_', ' ')}"
    raw = order.get(feat, None)
    shown = "unknown (imputed)" if raw is None or (isinstance(raw, float) and pd.isna(raw)) else raw
    return f"{feat.replace('_', ' ')} = {shown}"


def approaches(y: pd.Series, freq: dict) -> dict:
    spw = float((y == 0).sum() / (y == 1).sum())
    lr = lambda **kw: LogisticRegression(max_iter=2000, **kw)  # noqa: E731
    return {
        "(a) logistic regression, default": F.make_pipeline(lr(), freq, linear=True),
        "(b) logistic regression, class weights": F.make_pipeline(lr(class_weight="balanced"), freq, linear=True),
        "(c) logistic regression + SMOTE (train folds only)": F.make_pipeline(lr(), freq, linear=True,
                                                                              sampler=SMOTE(random_state=config.SEED)),
        "(d) random forest, class weights": F.make_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced", n_jobs=1,
                                   random_state=config.SEED), freq, linear=False),
        "(e) XGBoost, scale_pos_weight": F.make_pipeline(
            XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, scale_pos_weight=spw,
                          random_state=config.SEED, n_jobs=1, eval_metric="logloss"), freq, linear=False),
    }


def main() -> None:
    train, test = F.load_split()
    y, y_test = train[TARGET], test[TARGET]
    freq = F.restaurant_freq_counts(train)
    rep = Report("Part B Stage 2 - Cancellation-risk classifier")

    # ------------------------------------------------------------------ 9. framing
    pos_rate_test = y_test.mean()
    dummy = DummyClassifier(strategy="most_frequent").fit(train, y)
    dummy_acc = accuracy_score(y_test, dummy.predict(test))
    rep.h2("1. Framing and imbalance diagnostics")
    rep.text("Positive class: `cancelled = 1` (the order is cancelled before delivery). Prediction is made at order time.")
    rep.table(pd.DataFrame([("train", int((y == 0).sum()), int((y == 1).sum()), y.mean()),
                            ("test", int((y_test == 0).sum()), int((y_test == 1).sum()), pos_rate_test)],
                           columns=["set", "completed (0)", "cancelled (1)", "positive rate"]))
    rep.text(f"'Never cancelled' dummy accuracy on test = **{dummy_acc:.4f}**; no-skill PR-AUC = positive rate = **{pos_rate_test:.4f}**.")
    rep.text("Accuracy is dominated by the 93 percent majority, so a model that never flags anything already scores about 0.93 "
             "while catching zero cancellations. ROC-AUC rewards ranking the many easy negatives and looks flattering under "
             "imbalance, whereas precision-recall AUC focuses on how well the rare positives are found and how clean the flags are, "
             "which is what the operations team pays for.")

    # ------------------------------------------------------------------ 10. leakage audit
    num_leaky = F.NUMERIC_FEATURES + LEAKY
    leak_prep = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num_leaky),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), F.CATEGORICAL_FEATURES)])
    leak_pipe = Pipeline([("features", FunctionTransformer(leaky_features, kw_args={"freq_counts": freq})),
                          ("prep", leak_prep), ("model", LogisticRegression(max_iter=2000))]).fit(train, y)
    leak_auc = roc_auc_score(y_test, leak_pipe.predict_proba(test)[:, 1])
    print(f"[B2] leaky model test ROC-AUC = {leak_auc:.4f}")
    rep.h2("2. Leakage audit with evidence")
    rep.text(f"A plain logistic regression that also sees `refund_issued` and `delivery_time_min` reaches test **ROC-AUC = {leak_auc:.4f}** "
             "- suspiciously close to perfect. `refund_issued` is set to 1 for every cancelled order *after* the outcome, and "
             "`delivery_time_min` is only known once the order has been delivered; neither exists when the order is placed. "
             "Both are removed and the leak-free feature set of Stage 1 is used for everything below.")
    register = pd.DataFrame(F.LEAKAGE_REGISTER, columns=["column", "decision", "reason"])
    register.loc[register.column == "delivery_time_min", ["decision", "reason"]] = [
        "excluded", "Known only after delivery; demonstrated leak (see AUC above)."]
    register.loc[register.column == "refund_issued", ["decision", "reason"]] = [
        "excluded", "Post-outcome: 1 for every cancelled order; demonstrated leak."]
    register.loc[register.column == "cancelled", ["decision", "reason"]] = ["target", "Label of this model."]
    rep.text("Updated leakage register for order time (same availability decision as Stage 1 for prep_time_min and rider_load):")
    rep.table(register)

    # ------------------------------------------------------------------ 11. logistic regression
    lr_default = F.make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True).fit(train, y)
    prob = lr_default.predict_proba(test)[:, 1]
    pred = lr_default.predict(test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    p_hand, r_hand = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn)
    f1_hand = 2 * p_hand * r_hand / (p_hand + r_hand) if p_hand + r_hand else 0.0
    p_lib = precision_score(y_test, pred, zero_division=0); r_lib = recall_score(y_test, pred); f1_lib = f1_score(y_test, pred)
    assert abs(p_hand - p_lib) < 1e-12 and abs(r_hand - r_lib) < 1e-12 and abs(f1_hand - f1_lib) < 1e-12
    print(f"[B2] hand-computed P/R/F1 = {p_hand:.4f}/{r_hand:.4f}/{f1_hand:.4f} equal library values (assert passed)")
    lr_bal = F.make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, linear=True).fit(train, y)
    pred_bal = lr_bal.predict(test)
    tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_test, pred_bal).ravel()
    rep.h2("3. Logistic regression")
    rep.table(pd.DataFrame([
        ("default", tn, fp, fn, tp, p_lib, r_lib, f1_lib),
        ("class_weight='balanced'", tn_b, fp_b, fn_b, tp_b, precision_score(y_test, pred_bal), recall_score(y_test, pred_bal), f1_score(y_test, pred_bal)),
    ], columns=["model (threshold 0.5)", "TN", "FP", "FN", "TP", "precision", "recall", "F1"]), digits=4)
    rep.text(f"Hand check (default model) from the confusion cells: precision = TP/(TP+FP) = {p_hand:.4f}, recall = TP/(TP+FN) = "
             f"{r_hand:.4f}, F1 = 2PR/(P+R) = {f1_hand:.4f} - asserted equal to scikit-learn's values.")
    rep.text("Class predictions vs predicted probabilities for five test orders (the class is just probability >= 0.5):")
    rep.table(pd.DataFrame({"order_id": test["order_id"].head(5), "P(cancel)": prob[:5], "predicted class": pred[:5],
                            "actual": y_test.head(5)}), digits=4)
    rep.text("With default weights almost no probability crosses 0.5, so the default model rarely flags anything; "
             "balanced class weights shift probabilities up, trading precision for much higher recall.")

    # ------------------------------------------------------------------ 12. five approaches
    scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
    folds = M.classification_kfold()
    rows, pipes = [], approaches(y, freq)
    for name, p in pipes.items():
        cv = cross_validate(p, train, y, cv=folds, scoring=scoring, n_jobs=-1)
        rows.append((name, *(cv[f"test_{k}"].mean() for k in scoring), cv["test_pr_auc"].std()))
        print(f"[B2] {name:52s} PR-AUC={rows[-1][4]:.4f}±{rows[-1][6]:.4f}")
    comp = pd.DataFrame(rows, columns=["approach", "precision", "recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC fold SD"])
    comp = comp.sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    best_name = comp.loc[0, "approach"]
    gap = comp.loc[0, "PR-AUC"] - comp.loc[1, "PR-AUC"]
    near_tie = gap < comp.loc[0, "PR-AUC fold SD"]
    rep.h2("4. Resampling inside the validation loop - five approaches")
    rep.text("Stratified 5-fold CV (shuffle=True, random_state=42), identical folds for every approach; metrics at threshold 0.5 "
             "except the two AUCs. SMOTE sits inside an `imblearn.pipeline.Pipeline` "
             "(`features -> prep -> sampler -> model`): imblearn calls the sampler only during `fit`, so only the training folds "
             "are oversampled; validation folds and the test set are never resampled.")
    rep.table(comp, digits=4)
    rep.text(f"Best by mean CV PR-AUC: **{best_name}**. The gap to the runner-up ({comp.loc[1, 'approach']}) is {gap:.4f}, "
             + ("which is **smaller than one fold standard deviation**, so this is a statistical near-tie; we still pick by the "
                "stated criterion." if near_tie else "larger than one fold standard deviation."))

    # ------------------------------------------------------------------ 13. trees + Gini
    tree_prep = F.make_pipeline(DecisionTreeClassifier(), freq, linear=False)[:-1].fit(train)
    Xtr, Xte = tree_prep.transform(train), tree_prep.transform(test)
    names = tree_prep[-1].get_feature_names_out()
    full_tree = DecisionTreeClassifier(criterion="gini", random_state=config.SEED).fit(Xtr, y)
    pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=config.SEED).fit(Xtr, y)
    tree_rows = []
    for label, t in [("unpruned (no depth limit)", full_tree), ("pruned (max_depth=4, min_samples_leaf=50)", pruned)]:
        a_tr = average_precision_score(y, t.predict_proba(Xtr)[:, 1]); a_te = average_precision_score(y_test, t.predict_proba(Xte)[:, 1])
        tree_rows.append((label, t.get_depth(), t.get_n_leaves(), a_tr, a_te, a_tr - a_te))
    p1 = y.mean()
    gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
    gini_lib = float(full_tree.tree_.impurity[0])
    assert abs(gini_hand - gini_lib) < 1e-9
    print(f"[B2] root Gini hand={gini_hand:.10f} library={gini_lib:.10f} (assert passed)")
    rep.h2("5. Interpretable tree and pruning")
    rep.table(pd.DataFrame(tree_rows, columns=["tree", "depth", "leaves", "train PR-AUC", "test PR-AUC", "train-test gap"]), digits=4)
    rep.text(f"Pruning cuts the train-test PR-AUC gap from {tree_rows[0][5]:.3f} to {tree_rows[1][5]:.3f}: the unpruned tree memorises "
             "the training set, the pruned tree generalises.")
    rep.text(f"Root-node Gini by hand: 1 - (p0^2 + p1^2) with p1 = {p1:.6f} -> **{gini_hand:.10f}**; library `tree_.impurity[0]` = "
             f"**{gini_lib:.10f}** (asserted equal within 1e-9).")
    rep.text("Pruned tree rules (depth <= 4):")
    rep.code(export_text(pruned, feature_names=list(names), max_depth=4))

    # ------------------------------------------------------------------ 14. threshold by cost
    chosen = clone(pipes[best_name])
    oof = cross_val_predict(chosen, train, y, cv=folds, method="predict_proba", n_jobs=-1)[:, 1]
    sweep = M.cost_sweep(y, oof)
    threshold = M.best_threshold(y, oof)
    final = chosen.fit(train, y)
    test_prob = final.predict_proba(test)[:, 1]
    at_t, at_half = M.classification_at(y_test, test_prob, threshold), M.classification_at(y_test, test_prob, 0.5)
    print(f"[B2] chosen threshold (train OOF) = {threshold:.2f}; test cost/1000 = {at_t['cost_per_1000']:.1f} vs {at_half['cost_per_1000']:.1f} at 0.5")
    config.CANCEL_THRESHOLD.parent.mkdir(exist_ok=True)
    human_call_threshold = max(threshold, M.best_threshold(y, oof, cost_fp=config.COST_HUMAN_CALL))
    json.dump({"threshold": threshold, "model": best_name, "chosen_on": "training out-of-fold probabilities (stratified 5-fold)",
               "cost_fn_inr": config.COST_FN, "cost_fp_inr": config.COST_FP,
               "oof_cost_per_1000_at_threshold": float(sweep.cost_per_1000.min()),
               "human_call_threshold": human_call_threshold,
               "human_call_threshold_rule": f"cost-optimal OOF threshold when a flag costs a INR {config.COST_HUMAN_CALL:.0f} human call"},
              open(config.CANCEL_THRESHOLD, "w"), indent=2)
    rep.h2("6. Threshold tuning by business cost")
    rep.text(f"Out-of-fold probabilities of **{best_name}** on the training set; cost per 1,000 orders = "
             "(120 x FN + 15 x FP) / n x 1000, swept from 0.05 to 0.95 in steps of 0.01. Selected sweep points:")
    show = sweep[sweep.threshold.isin(np.round(np.r_[np.arange(0.05, 0.96, 0.05), threshold], 2))].drop_duplicates()
    rep.table(show, digits=2)
    rep.text(f"Lowest training-OOF cost at **threshold = {threshold:.2f}** ({sweep.cost_per_1000.min():.1f} INR / 1,000 orders), saved to "
             "`models/cancel_threshold.json`. Applied unchanged to the test set:")
    rep.table(pd.DataFrame([at_t, at_half]), digits=4)
    never_flag = M.cost_per_1000(y_test, np.zeros(len(y_test)), 0.5)
    diff = at_t["cost_per_1000"] - at_half["cost_per_1000"]
    rep.text(f"On the test set the cost-tuned threshold costs **{at_t['cost_per_1000']:.1f} INR per 1,000 orders** versus "
             f"**{at_half['cost_per_1000']:.1f}** at 0.5 ({'+' if diff >= 0 else ''}{diff:.1f}); flagging nothing would cost {never_flag:.1f}. "
             "Because a missed cancellation costs 8 times a confirmation call, the cost-optimal rule flags far more orders than a "
             "precision-oriented rule would. The chosen threshold is not 'low' on this model's scale because class weighting already "
             "shifts its scores upward (the scores are not calibrated probabilities). "
             + ("On the test set 0.5 happens to be marginally cheaper; the difference is within the noise of about 157 test cancellations "
                "(a handful of orders), and choosing 0.5 after looking at the test set would be test-set tuning, so the training-OOF "
                "threshold is kept." if diff > 0 else "The training-OOF choice also generalises to the test set."))

    # ------------------------------------------------------------------ 15. SHAP
    xgb_name = "(e) XGBoost, scale_pos_weight"
    xgb_pipe = final if best_name == xgb_name else clone(pipes[xgb_name]).fit(train, y)
    X_shap = xgb_pipe[:-1].transform(test)
    shap_names = xgb_pipe[-2].get_feature_names_out()
    explainer = shap.TreeExplainer(xgb_pipe[-1])
    sv = explainer.shap_values(X_shap)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = xgb_pipe[-1].predict(X_shap, output_margin=True)
    global_imp = pd.Series(np.abs(sv).mean(axis=0), index=shap_names).sort_values(ascending=False).head(5)
    xgb_prob = xgb_pipe.predict_proba(test)[:, 1]
    order_idx = {"highest risk": int(np.argmax(xgb_prob)), "median risk": int(np.argsort(xgb_prob)[len(xgb_prob) // 2]),
                 "lowest risk": int(np.argmin(xgb_prob))}
    rep.h2("7. Explanation with SHAP (XGBoost, TreeExplainer, log-odds margin)")
    rep.text("Global importance - top five features by mean |SHAP| on the test set:")
    rep.table(global_imp.rename("mean |SHAP|").reset_index().rename(columns={"index": "feature"}), digits=4)
    rows = []
    for label, i in order_idx.items():
        recon = base + sv[i].sum()
        assert abs(recon - margin[i]) < 1e-4, f"SHAP additivity failed for {label}"
        top = pd.Series(sv[i], index=shap_names).reindex(pd.Series(sv[i], index=shap_names).abs().sort_values(ascending=False).index).head(3)
        rows.append((label, int(test.order_id.iloc[i]), xgb_prob[i], base, margin[i], recon,
                     "; ".join(f"{n} {v:+.3f}" for n, v in top.items())))
    print("[B2] SHAP additivity (base + sum == raw margin) passed for 3 orders")
    rep.table(pd.DataFrame(rows, columns=["order", "order_id", "P(cancel)", "base value", "raw margin", "base + sum SHAP", "top-3 contributions"]), digits=4)
    rep.text("Additivity asserted for all three orders: |base value + sum of SHAP values - raw log-odds margin| < 1e-4.")
    action = {"highest risk": "confirm this order with the customer before dispatching a rider.",
              "median risk": "no action needed beyond normal tracking.",
              "lowest risk": "no action needed; it is very unlikely to be cancelled."}
    for label, i in order_idx.items():
        o = test.iloc[i]
        contrib = pd.Series(sv[i], index=shap_names)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
        built = F.build_features(test.iloc[[i]], freq).iloc[0]  # the order as the model saw it (before imputation)
        drivers = ", ".join(f"{plain_feature(n, built)} {'raises' if v > 0 else 'lowers'} the risk" for n, v in top.items())
        rep.text(f"- **{label}** (order {int(o.order_id)}, P = {xgb_prob[i]:.2f}): {drivers}; ops: {action[label]}")

    # ------------------------------------------------------------------ 16. save
    size_mb = M.save_model(final, config.CANCEL_PIPELINE)
    print(f"[B2] saved {config.CANCEL_PIPELINE} ({size_mb:.3f} MB)")
    rep.h2("8. Artefacts")
    rep.text(f"`models/cancel_pipeline.joblib` ({size_mb:.3f} MB, SHA-256 `{sha256_file(config.CANCEL_PIPELINE)}`), first step "
             f"`FunctionTransformer(build_features, ...)`; `models/cancel_threshold.json` holds threshold {threshold:.2f}. "
             "Never load a model file from an untrusted source.")
    rep.write(REPORT_PATH)
    print(f"[B2] report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
