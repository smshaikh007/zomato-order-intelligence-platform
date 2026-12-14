"""Part C: segmentation, anomaly detection and item-based recommendation.

Run:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
Writes reports/partC_customer_intelligence.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src import anomaly as A, config, segmentation as S
from src.recommender import ItemBasedCF
from src.reporting import Report

REPORT_PATH = config.REPORTS_DIR / "partC_customer_intelligence.md"


def segmentation_section(rep: Report) -> None:
    customers = pd.read_csv(config.CUSTOMERS)
    X = S.standardise(customers)
    table, models = S.k_sweep(X)
    elbow = S.elbow_k(table)
    best_dunn = int(table.loc[table["Dunn index"].idxmax(), "K"])
    k = elbow if elbow == best_dunn else best_dunn
    print(f"[C] elbow K={elbow}, best Dunn K={best_dunn}, chosen K={k}")
    rep.h2("1. Segmentation (K-Means, 10 initialisations, seed 42)")
    rep.text("Features standardised (z-scores): monthly_orders, avg_order_value_inr, promo_share, late_night_share. "
             "Dunn index computed from its definition: minimum distance between points in different clusters divided by the "
             "maximum distance between two points in the same cluster (higher is better).")
    rep.table(table, digits=4)
    rep.text(f"Elbow (largest bend in WCSS, second difference): **K = {elbow}**. Highest Dunn index: **K = {best_dunn}**. "
             f"Chosen **K = {k}**: " + (
                 "both criteria agree - WCSS falls steeply up to this K and flattens afterwards, and the clusters are best separated "
                 "relative to their spread here." if elbow == best_dunn else
                 "the elbow is ambiguous, so the separation criterion (Dunn) decides; WCSS gains beyond this K are small."))

    km = models[k]
    customers["segment"] = km.labels_
    profile = customers.groupby("segment")[S.BEHAVIOUR_COLS].mean()
    profile.insert(0, "size", customers.groupby("segment").size())
    names = S.name_segments(profile)
    profile["business name"] = [names[i][0] for i in profile.index]
    profile["recommended action"] = [names[i][1] for i in profile.index]
    rep.h2("2. Segment profiles (unscaled means)")
    rep.table(profile.reset_index(), digits=3)

    evr, n95, cent = S.pca_summary(X, km.cluster_centers_)
    assert abs(evr.explained_variance_ratio.sum() - 1) < 1e-6
    cent.insert(0, "segment", [f"{i} - {names[i][0]}" for i in range(k)])
    rep.h3("PCA on the four standardised features")
    rep.table(evr, digits=4)
    rep.text(f"Sum of explained-variance ratios = {evr.explained_variance_ratio.sum():.6f}. Components needed for 95 percent of the variance: **{n95}**.")
    rep.text("Cluster centroids in the first two principal components:")
    rep.table(cent, digits=3)
    rep.text("Limitation: with only four features PCA barely compresses anything (several components are needed for 95 percent), "
             "and each component mixes all four behaviours, so the axes have no clean business meaning. PCA is also linear and "
             "variance-driven, so it can hide segment differences that lie in low-variance directions.")


def anomaly_section(rep: Report) -> None:
    orders = A.load_cleaned_orders()
    truth_ids = set(pd.read_csv(config.ANOMALY_TRUTH)["order_id"])
    truth = orders["order_id"].isin(truth_ids).to_numpy()
    methods = {
        "z-score |z| > 3 (order_value_inr)": A.zscore_flags(orders["order_value_inr"]),
        "IQR rule (order_value_inr)": A.iqr_flags(orders["order_value_inr"]),
        "isolation forest (5 features, contamination 0.01)": A.isolation_flags(orders, 0.01),
    }
    table = pd.DataFrame([{"method": m, **A.score(f, truth)} for m, f in methods.items()])
    sens = pd.DataFrame([{"contamination": c, **A.score(A.isolation_flags(orders, c), truth)} for c in (0.005, 0.01, 0.02)])
    skew = stats.skew(pd.read_csv(config.TRAIN)["order_value_inr"])
    z_tab = table.iloc[0]
    print(f"[C] anomaly F1: " + ", ".join(f"{r.method.split(' ')[0]}={r.F1:.3f}" for r in table.itertuples()))
    rep.h2("3. Anomaly detection (cleaned train + test orders)")
    rep.text(f"{len(orders):,} cleaned orders; missing numeric values imputed with the median. {int(truth.sum())} of the 120 injected "
             f"anomalies survive cleaning (the others were removed with impossible rows) and are the ground truth here.")
    rep.table(table, digits=4)
    rep.h2("4. Sensitivity of the isolation forest")
    rep.table(sens, digits=4)
    best = table.sort_values("F1", ascending=False).iloc[0]
    iso = table.iloc[2]
    vals = orders["order_value_inr"]
    rep.text(f"""
**Deployment choice.** We would deploy the **{best['method'].split(' (')[0]}**: it has the best F1 in our table ({best['F1']:.3f}; isolation
forest {iso['F1']:.3f}) and is trivial to run and explain. A z-score rule fails when data are strongly skewed, so mean and SD do not
describe the bulk, and when many extreme values inflate the mean and SD (masking), pushing true outliers below |z| = 3. Both
conditions are present here - skewness of order_value_inr is {skew:.2f} and the SD is inflated to INR {vals.std():,.0f} against a median of
INR {vals.median():,.0f} - but these anomalies are so extreme and rare (about 1 percent) that masking does not hide them (recall
{z_tab['recall']:.0%}). If anomalies became milder or more frequent, we would switch to the isolation forest.""")


def recommender_section(rep: Report) -> None:
    ratings = pd.read_csv(config.INTERACTIONS)
    n_users, n_items = ratings.user_id.nunique(), ratings.restaurant_id.nunique()
    sparsity_panel = 1 - len(ratings) / (3000 * 80)
    sparsity_obs = 1 - len(ratings) / (n_users * n_items)
    tr, te = train_test_split(ratings, test_size=0.2, random_state=config.SEED)
    cf = ItemBasedCF().fit(tr)
    global_rmse = float(np.sqrt(((te.rating - tr.rating.mean()) ** 2).mean()))
    preds = np.array([cf.predict(u, i) for u, i in zip(te.user_id, te.restaurant_id)])
    item_rmse = float(np.sqrt(((te.rating.to_numpy() - preds) ** 2).mean()))
    print(f"[C] recommender RMSE global={global_rmse:.4f} item-based={item_rmse:.4f}")
    full = ItemBasedCF().fit(ratings)
    lists = []
    for u in (1, 2, 3):
        rated = set(ratings.loc[ratings.user_id == u, "restaurant_id"])
        recs = full.recommend(u, rated)
        assert not rated & {r for r, _ in recs}
        lists.append((u, len(rated), round(full.user_mean[u], 3), ", ".join(str(r) for r, _ in recs),
                      ", ".join(f"{p:.3f}" for _, p in recs)))
        print(f"[C] user {u} top-5: {[r for r, _ in recs]}")
    rep.h2("5. Item-based collaborative filtering")
    rep.text(f"{len(ratings):,} ratings from {n_users:,} users on {n_items} restaurants. Sparsity = 1 - ratings / (3,000 x 80) = "
             f"**{sparsity_panel:.4f}** (over observed users only: {sparsity_obs:.4f}).")
    rep.text("Hold-out: 20 percent of ratings at random (seed 42). User means and item-item cosine similarities (mean-centred "
             "columns, unrated = 0) are fitted on the 80 percent training ratings only. Neighbour rule: among restaurants the user "
             "rated with similarity > 0 to the target, keep the 10 most similar (ties -> smaller restaurant_id); prediction = user mean "
             "+ sum(sim x centred rating) / sum(|sim|); no positive neighbour -> user mean; unknown user -> global training mean.")
    rep.table(pd.DataFrame([("global-mean predictor", global_rmse), ("item-based CF", item_rmse)], columns=["predictor", "test RMSE"]), digits=4)
    rep.text(f"The item-based predictor is **{'lower' if item_rmse < global_rmse else 'higher'}** ({item_rmse:.3f} vs {global_rmse:.3f}). "
             f"Even at {sparsity_panel:.1%} sparsity each user still has about {len(tr) / n_users:.1f} training ratings, and restaurants "
             "share hidden cuisine-taste structure, so the few co-ratings that exist carry real signal; the user mean alone already "
             "removes a large part of the error that the global mean ignores.")
    rep.text("Top-5 recommendations after refitting on all ratings (already-rated restaurants excluded; sorted by predicted rating "
             "rounded to 6 decimals, ties -> smaller restaurant_id):")
    rep.table(pd.DataFrame(lists, columns=["user_id", "ratings", "user mean", "top-5 restaurants", "predicted ratings"]))


def main() -> None:
    rep = Report("Part C - Customer segmentation, anomaly detection and recommendation")
    segmentation_section(rep)
    anomaly_section(rep)
    recommender_section(rep)
    rep.write(REPORT_PATH)
    print(f"[C] report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
