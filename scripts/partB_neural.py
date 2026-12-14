"""Part B Stage 3: neural-network challenger to the Stage 2 cancellation model.

Run:  PYTHONPATH=. python scripts/partB_neural.py   (after scripts/partB_cancel.py)
Reuses the fitted Stage 2 preprocessing (features + prep steps of models/cancel_pipeline.joblib).
Writes models/cancel_mlp.pt and reports/partB_neural_challenger.md.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src import config, features as F, modeling as M
from src.neural import CancelMLP, formula_param_count, predict_logits, train_mlp
from src.reporting import Report

REPORT_PATH = config.REPORTS_DIR / "partB_neural_challenger.md"


def main() -> None:
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    train, test = F.load_split()
    stage2 = joblib.load(config.CANCEL_PIPELINE)
    stage2_threshold = json.load(open(config.CANCEL_THRESHOLD))["threshold"]
    prep = stage2[:2]  # ("features", "prep") - the same fitted preprocessing as Stage 2
    X = np.asarray(prep.transform(train), dtype=np.float32)
    X_test = np.asarray(prep.transform(test), dtype=np.float32)
    y, y_test = train[config.CANCEL_TARGET].to_numpy(), test[config.CANCEL_TARGET].to_numpy()
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.SEED)

    n_in = X.shape[1]
    model = CancelMLP(n_in)
    by_formula, by_torch = formula_param_count(n_in), sum(p.numel() for p in model.parameters())
    assert by_formula == by_torch
    print(f"[B3] parameters: formula={by_formula} torch={by_torch} (equal)")

    model, history, best_epoch, best_val_logits = train_mlp(X_tr, y_tr, X_val, y_val, seed=config.SEED,
                                                            ckpt_path=config.CANCEL_MLP)
    reloaded = CancelMLP(n_in)  # freshly constructed, then weights loaded from disk
    reloaded.load_state_dict(torch.load(config.CANCEL_MLP))
    diff = float(np.max(np.abs(predict_logits(reloaded, X_val) - best_val_logits)))
    assert diff < 1e-6
    print(f"[B3] best epoch {best_epoch}/{len(history)}; checkpoint reload max |logit diff| = {diff:.2e}")

    # threshold for the MLP: cost sweep on VALIDATION predictions (never the test set)
    val_prob = 1 / (1 + np.exp(-predict_logits(reloaded, X_val)))
    mlp_threshold = M.best_threshold(y_val, val_prob)
    mlp_test = 1 / (1 + np.exp(-predict_logits(reloaded, X_test)))
    s2_test = stage2.predict_proba(test)[:, 1]
    cmp = pd.DataFrame([
        {"model": f"Stage 2 best ({json.load(open(config.CANCEL_THRESHOLD))['model']})", **M.classification_at(y_test, s2_test, stage2_threshold)},
        {"model": "MLP challenger", **M.classification_at(y_test, mlp_test, mlp_threshold)},
    ])[["model", "threshold", "pr_auc", "recall", "precision", "cost_per_1000", "TP", "FP", "FN", "TN"]]
    json.dump({"n_inputs": n_in, "threshold": mlp_threshold, "best_epoch": best_epoch}, open(config.CANCEL_MLP_META, "w"), indent=2)
    print(f"[B3] test PR-AUC stage2={cmp.pr_auc[0]:.4f} mlp={cmp.pr_auc[1]:.4f}; cost/1000 stage2={cmp.cost_per_1000[0]:.1f} mlp={cmp.cost_per_1000[1]:.1f}")

    rep = Report("Part B Stage 3 - Neural-network challenger (PyTorch)")
    rep.h2("1. Architecture")
    rep.text(f"""`src/neural.py::CancelMLP` (subclass of `nn.Module`): input ({n_in} preprocessed features from the fitted Stage 2
preprocessing) -> Linear(64) -> BatchNorm1d -> ReLU -> Linear(32) -> BatchNorm1d -> ReLU -> Linear(1) (raw logit; no batch norm and no
activation on the output). All linear layers use He (Kaiming normal, ReLU gain) initialisation with zero biases.""")
    rep.table(pd.DataFrame([
        ("Linear in->64", f"{n_in} x 64 + 64", n_in * 64 + 64), ("BatchNorm 64", "2 x 64", 128),
        ("Linear 64->32", "64 x 32 + 32", 64 * 32 + 32), ("BatchNorm 32", "2 x 32", 64),
        ("Linear 32->1", "32 x 1 + 1", 33), ("total (formula)", "", by_formula),
        ("total (sum p.numel())", "", by_torch)], columns=["layer", "formula", "parameters"]))
    rep.text("Both counts are asserted equal.")
    rep.h2("2. Training setup")
    rep.text(f"""Loss: `BCEWithLogitsLoss(pos_weight = negatives/positives = {(y_tr == 0).sum() / (y_tr == 1).sum():.2f})` to counter imbalance;
optimiser Adam (lr 1e-3); `ReduceLROnPlateau` (mode max on validation PR-AUC, factor 0.5, patience 3). DataLoader with mini-batches of 256,
shuffled. Each batch: zero_grad -> forward -> loss -> backward -> step. Evaluation runs under `torch.no_grad()`. Validation = 20 percent of the
training set (stratified, seed 42). Early stopping on validation PR-AUC with patience 8, cap 60 epochs.""")
    rep.h2("3. Epoch log")
    rep.table(pd.DataFrame(history), digits=5)
    rep.text(f"Best validation PR-AUC at epoch **{best_epoch}**; training stopped after epoch {len(history)}. Checkpoint "
             f"`models/cancel_mlp.pt` reloaded into a freshly constructed model: max |logit difference| on the validation set = {diff:.2e} (< 1e-6).")
    rep.h2("4. Test-set comparison")
    rep.text(f"Thresholds are chosen by business cost without the test set: Stage 2 on training out-of-fold probabilities ({stage2_threshold:.2f}), "
             f"the MLP on its validation predictions ({mlp_threshold:.2f}).")
    rep.table(cmp, digits=4)
    s2_better = cmp.cost_per_1000[0] <= cmp.cost_per_1000[1]
    rep.h2("5. Recommendation")
    rec = (f"Serve the **{'Stage 2 model' if s2_better else 'MLP'}**. On the same test orders the Stage 2 model reaches PR-AUC "
           f"{cmp.pr_auc[0]:.3f} and costs {cmp.cost_per_1000[0]:.0f} INR per 1,000 orders, against PR-AUC {cmp.pr_auc[1]:.3f} and "
           f"{cmp.cost_per_1000[1]:.0f} INR for the network"
           + (f", so the network is both less accurate and about {cmp.cost_per_1000[1] - cmp.cost_per_1000[0]:.0f} INR per 1,000 orders "
              "more expensive to operate. " if s2_better else ". ")
           + "The tree model is also easier to explain: tree-SHAP values tell an operations manager which inputs drove a flag, "
             "while the network needs extra tooling. It is a single scikit-learn pipeline, cheap to retrain and deterministic. "
             "The cancellation signal is close to additive, which trees and linear models already capture; extra depth adds variance, "
             "not information. Revisit the challenger if richer non-linear inputs (live traffic, rider history) arrive.")
    assert len(rec.split()) <= 150, f"recommendation is {len(rec.split())} words"
    rep.text(rec)
    rep.write(REPORT_PATH)
    print(f"[B3] report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
