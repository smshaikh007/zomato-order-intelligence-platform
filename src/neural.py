"""Part B Stage 3: PyTorch MLP challenger for cancellation risk."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CancelMLP(nn.Module):
    """input -> [Linear 64 -> BatchNorm -> ReLU] -> [Linear 32 -> BatchNorm -> ReLU] -> Linear 1 (logit)."""

    def __init__(self, n_in: int):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)  # no batch norm, no activation: raw logit
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def formula_param_count(n_in: int) -> int:
    """Linear layers: in*out + out (bias); each BatchNorm adds a scale and a shift per unit."""
    linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batchnorm = 2 * 64 + 2 * 32
    return linear + batchnorm


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


def train_mlp(X_tr, y_tr, X_val, y_val, seed: int = 42, max_epochs: int = 60, patience: int = 8,
              ckpt_path=None) -> tuple[CancelMLP, list[dict], int, np.ndarray]:
    """Mini-batch training with early stopping on validation PR-AUC and ReduceLROnPlateau."""
    torch.manual_seed(seed)
    model = CancelMLP(X_tr.shape[1])
    pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    loader = DataLoader(TensorDataset(torch.as_tensor(X_tr, dtype=torch.float32), torch.as_tensor(y_tr, dtype=torch.float32)),
                        batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))
    X_val_t, y_val_t = torch.as_tensor(X_val, dtype=torch.float32), torch.as_tensor(y_val, dtype=torch.float32)
    history, best_auc, best_epoch, bad = [], -1.0, 0, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()            # 1. zero gradients
            logits = model(xb)               # 2. forward pass
            loss = loss_fn(logits, yb)       # 3. loss
            loss.backward()                  # 4. backward pass
            optimizer.step()                 # 5. optimiser step
            total += loss.item() * len(xb); n += len(xb)
        model.eval()
        with torch.no_grad():                # evaluation without gradient tracking
            val_logits = model(X_val_t)
            val_loss = loss_fn(val_logits, y_val_t).item()
        val_auc = average_precision_score(y_val, torch.sigmoid(val_logits).numpy())
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_auc)
        improved = val_auc > best_auc
        if improved:
            best_auc, best_epoch, bad = val_auc, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
            best_val_logits = val_logits.numpy().copy()  # logits of the model exactly as saved
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_pr_auc": val_auc,
                        "lr": lr, "note": "best (checkpoint saved)" if improved else ""})
        if bad >= patience:
            history[-1]["note"] = f"early stop: no improvement for {patience} epochs"
            break
    return model, history, best_epoch, best_val_logits
