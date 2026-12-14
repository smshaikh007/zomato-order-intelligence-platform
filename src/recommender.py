"""Part C: item-based collaborative filtering with mean-centred cosine similarity.

Prediction rule for user u and restaurant i:
  neighbours = restaurants u rated (in the fitted data) with similarity to i > 0, top 10 by similarity
               (ties -> smaller restaurant_id);
  pred = mean_u + sum(sim * centred_rating) / sum(|sim|);
  no positive neighbour -> mean_u; user without ratings -> global mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_NEIGHBOURS = 10


class ItemBasedCF:
    def fit(self, ratings: pd.DataFrame) -> "ItemBasedCF":
        self.items = np.sort(ratings["restaurant_id"].unique())
        self.item_pos = {r: k for k, r in enumerate(self.items)}
        self.global_mean = float(ratings["rating"].mean())
        self.user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()
        self.user_rated: dict[int, dict[int, float]] = {}
        centred = ratings.assign(c=ratings["rating"] - ratings["user_id"].map(self.user_mean))
        for u, grp in centred.groupby("user_id"):
            self.user_rated[u] = dict(zip(grp["restaurant_id"], grp["c"]))
        users = np.sort(ratings["user_id"].unique())
        upos = {u: k for k, u in enumerate(users)}
        M = np.zeros((len(users), len(self.items)))           # unrated entry = 0
        M[centred["user_id"].map(upos), centred["restaurant_id"].map(self.item_pos)] = centred["c"]
        norms = np.linalg.norm(M, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            S = (M.T @ M) / np.outer(norms, norms)
        self.sim = np.nan_to_num(S)
        return self

    def predict(self, user: int, item: int) -> float:
        if user not in self.user_rated:
            return self.global_mean
        mean_u = self.user_mean[user]
        if item not in self.item_pos:
            return mean_u
        i = self.item_pos[item]
        cands = [(self.sim[i, self.item_pos[j]], j, c) for j, c in self.user_rated[user].items()
                 if j != item and self.sim[i, self.item_pos[j]] > 0]
        if not cands:
            return mean_u
        cands.sort(key=lambda t: (-t[0], t[1]))               # highest similarity, ties -> smaller id
        top = cands[:N_NEIGHBOURS]
        num = sum(s * c for s, _, c in top)
        den = sum(abs(s) for s, _, _ in top)
        return mean_u + num / den

    def recommend(self, user: int, all_rated: set, n: int = 5) -> list[tuple[int, float]]:
        preds = [(int(item), self.predict(user, item)) for item in self.items if item not in all_rated]
        preds.sort(key=lambda t: (-round(t[1], 6), t[0]))
        return preds[:n]
