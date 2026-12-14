"""Part C: customer segmentation (K-Means + Dunn index) and PCA."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config

BEHAVIOUR_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def standardise(customers: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(customers[BEHAVIOUR_COLS])


def dunn_index(X: np.ndarray, labels: np.ndarray, dist: np.ndarray | None = None) -> float:
    """min distance between points of different clusters / max distance between points of the same cluster."""
    D = squareform(pdist(X)) if dist is None else dist
    same = labels[:, None] == labels[None, :]
    return float(D[~same].min() / D[same].max())


def k_sweep(X: np.ndarray, ks=range(2, 8)) -> tuple[pd.DataFrame, dict]:
    D = squareform(pdist(X))
    rows, models = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit(X)
        models[k] = km
        rows.append((k, km.inertia_, dunn_index(X, km.labels_, D)))
    return pd.DataFrame(rows, columns=["K", "WCSS", "Dunn index"]), models


def elbow_k(table: pd.DataFrame) -> int:
    """K at the largest second difference of WCSS (where the curve bends most)."""
    w = table["WCSS"].to_numpy()
    second = w[:-2] - 2 * w[1:-1] + w[2:]
    return int(table["K"].iloc[1 + int(np.argmax(second))])


def name_segments(profile: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Business name + action per cluster, assigned from the unscaled profile means."""
    names: dict[int, tuple[str, str]] = {}
    remaining = list(profile.index)
    rules = [
        ("late_night_share", "Late-night premium spenders",
         "Partner with late-opening premium restaurants and guarantee night-time rider coverage 22:00-01:00."),
        ("promo_share", "Frequent deal seekers",
         "Move them from blanket discounts to a loyalty/Gold subscription that rewards frequency instead of per-order promos."),
    ]
    for col, name, action in rules:
        if len(remaining) <= 1:
            break
        idx = profile.loc[remaining, col].idxmax()
        names[idx] = (name, action)
        remaining.remove(idx)
    for i, idx in enumerate(sorted(remaining, key=lambda r: profile.loc[r, "monthly_orders"])):
        label = "Occasional budget orderers" if i == 0 else f"Mainstream regulars {i}"
        names[idx] = (label, "Re-engagement push: a free-delivery coupon on a second order within 14 days to build habit.")
    return names


def pca_summary(X: np.ndarray, centers: np.ndarray) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    pca = PCA(random_state=config.SEED).fit(X)
    ratios = pca.explained_variance_ratio_
    evr = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(ratios))], "explained_variance_ratio": ratios,
                        "cumulative": np.cumsum(ratios)})
    n95 = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)
    c2 = pca.transform(centers)[:, :2]
    return evr, n95, pd.DataFrame(c2, columns=["PC1", "PC2"])
