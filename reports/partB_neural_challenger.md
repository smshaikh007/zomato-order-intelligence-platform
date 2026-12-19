# Part B Stage 3 - Neural-network challenger (PyTorch)


## 1. Architecture

`src/neural.py::CancelMLP` (subclass of `nn.Module`): input (34 preprocessed features from the fitted Stage 2
preprocessing) -> Linear(64) -> BatchNorm1d -> ReLU -> Linear(32) -> BatchNorm1d -> ReLU -> Linear(1) (raw logit; no batch norm and no
activation on the output). All linear layers use He (Kaiming normal, ReLU gain) initialisation with zero biases.

| layer | formula | parameters |
|---|---|---|
| Linear in->64 | 34 x 64 + 64 | 2240 |
| BatchNorm 64 | 2 x 64 | 128 |
| Linear 64->32 | 64 x 32 + 32 | 2080 |
| BatchNorm 32 | 2 x 32 | 64 |
| Linear 32->1 | 32 x 1 + 1 | 33 |
| total (formula) |  | 4545 |
| total (sum p.numel()) |  | 4545 |

Both counts are asserted equal.


## 2. Training setup

Loss: `BCEWithLogitsLoss(pos_weight = negatives/positives = 14.28)` to counter imbalance;
optimiser Adam (lr 1e-3); `ReduceLROnPlateau` (mode max on validation PR-AUC, factor 0.5, patience 3). DataLoader with mini-batches of 256,
shuffled. Each batch: zero_grad -> forward -> loss -> backward -> step. Evaluation runs under `torch.no_grad()`. Validation = 20 percent of the
training set (stratified, seed 42). Early stopping on validation PR-AUC with patience 8, cap 60 epochs.


## 3. Epoch log

| epoch | train_loss | val_loss | val_pr_auc | lr | note |
|---|---|---|---|---|---|
| 1 | 1.30021 | 1.15882 | 0.16880 | 0.00100 | best (checkpoint saved) |
| 2 | 1.14303 | 1.10462 | 0.20552 | 0.00100 | best (checkpoint saved) |
| 3 | 1.07934 | 1.08765 | 0.22484 | 0.00100 | best (checkpoint saved) |
| 4 | 1.04113 | 1.07175 | 0.24757 | 0.00100 | best (checkpoint saved) |
| 5 | 1.01029 | 1.06782 | 0.26138 | 0.00100 | best (checkpoint saved) |
| 6 | 0.98770 | 1.06329 | 0.27363 | 0.00100 | best (checkpoint saved) |
| 7 | 0.96445 | 1.06294 | 0.27428 | 0.00100 | best (checkpoint saved) |
| 8 | 0.94467 | 1.06691 | 0.27081 | 0.00100 |  |
| 9 | 0.92858 | 1.06454 | 0.27431 | 0.00100 | best (checkpoint saved) |
| 10 | 0.91497 | 1.07205 | 0.27499 | 0.00100 | best (checkpoint saved) |
| 11 | 0.90398 | 1.07430 | 0.26919 | 0.00100 |  |
| 12 | 0.88635 | 1.09212 | 0.26619 | 0.00100 |  |
| 13 | 0.87015 | 1.08539 | 0.26788 | 0.00100 |  |
| 14 | 0.85627 | 1.10743 | 0.25990 | 0.00100 |  |
| 15 | 0.84119 | 1.10589 | 0.26123 | 0.00050 |  |
| 16 | 0.83852 | 1.10855 | 0.25798 | 0.00050 |  |
| 17 | 0.83196 | 1.11598 | 0.25631 | 0.00050 |  |
| 18 | 0.82213 | 1.12024 | 0.25705 | 0.00050 | early stop: no improvement for 8 epochs |

Best validation PR-AUC at epoch **10**; training stopped after epoch 18. Checkpoint `models/cancel_mlp.pt` reloaded into a freshly constructed model: max |logit difference| on the validation set = 0.00e+00 (< 1e-6).


## 4. Test-set comparison

Thresholds are chosen by business cost without the test set: Stage 2 on training out-of-fold probabilities (0.54), the MLP on its validation predictions (0.56).

| model | threshold | pr_auc | recall | precision | cost_per_1000 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| Stage 2 best ((d) random forest, class weights) | 0.5400 | 0.3028 | 0.5287 | 0.2280 | 5,474.4983 | 83 | 281 | 74 | 1954 |
| MLP challenger | 0.5600 | 0.2728 | 0.5732 | 0.1782 | 5,963.6288 | 90 | 415 | 67 | 1820 |


## 5. Recommendation

Serve the **Stage 2 model**. On the same test orders the Stage 2 model reaches PR-AUC 0.303 and costs 5474 INR per 1,000 orders, against PR-AUC 0.273 and 5964 INR for the network, so the network is both less accurate and about 489 INR per 1,000 orders more expensive to operate. The tree model is also easier to explain: tree-SHAP values tell an operations manager which inputs drove a flag, while the network needs extra tooling. It is a single scikit-learn pipeline, cheap to retrain and deterministic. The cancellation signal is close to additive, which trees and linear models already capture; extra depth adds variance, not information. Revisit the challenger if richer non-linear inputs (live traffic, rider history) arrive.


## Author's summary

The neural network did not beat the Random Forest. It was a small network with 2 hidden layers (64 and 32 neurons, 4,545 parameters in total), and training stopped after 18 epochs because the validation score didn't improve for 8 epochs. The best version was from epoch 10. On the same test orders it caught 7 more cancellations than the Random Forest (90 vs 83), but it also gave 134 more useless alerts (415 vs 281). Its PR-AUC was lower too (0.273 vs 0.303), and it cost about ₹490 more per 1,000 orders. So I kept the Random Forest because it is more accurate and cheaper. It is also easier to explain, since SHAP shows why an order was flagged, and easier to retrain because it is a single scikit-learn pipeline.
