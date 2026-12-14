"""Part A hypothesis tests on the imputed TRAINING set (alpha = 0.05)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config

ALPHA = 0.05


def clear_vs_rain(train: pd.DataFrame, n: int = 500) -> dict:
    """Shapiro-Wilk on 500-row samples, then t-test if both normal, else Mann-Whitney U."""
    clear = train.loc[train["weather"] == "clear", "delivery_time_min"].sample(n, random_state=config.SEED)
    rain = train.loc[train["weather"] == "rain", "delivery_time_min"].sample(n, random_state=config.SEED)
    sw_clear, sw_rain = stats.shapiro(clear), stats.shapiro(rain)
    both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA
    if both_normal:
        res = stats.ttest_ind(clear, rain, equal_var=False)
        name = "Welch two-sample t-test"
    else:
        res = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        name = "Mann-Whitney U test"
    return {
        "shapiro_clear_W": sw_clear.statistic, "shapiro_clear_p": sw_clear.pvalue,
        "shapiro_rain_W": sw_rain.statistic, "shapiro_rain_p": sw_rain.pvalue,
        "both_normal": both_normal, "test": name, "statistic": float(res.statistic), "p_value": float(res.pvalue),
        "mean_clear": clear.mean(), "mean_rain": rain.mean(),
        "median_clear": clear.median(), "median_rain": rain.median(),
    }


def across_cities(train: pd.DataFrame, use_anova: bool) -> dict:
    groups = [train.loc[train["city"] == c, "delivery_time_min"] for c in config.CITIES]
    res = stats.f_oneway(*groups) if use_anova else stats.kruskal(*groups)
    return {"test": "one-way ANOVA" if use_anova else "Kruskal-Wallis H test",
            "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "means": {c: g.mean() for c, g in zip(config.CITIES, groups)}}


def payment_vs_cancel(train: pd.DataFrame) -> dict:
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    chi2, p, dof, expected = stats.chi2_contingency(observed)
    expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    return {"observed": observed, "expected": expected_df, "statistic": float(chi2), "p_value": float(p), "dof": int(dof)}


def mean_ci(train: pd.DataFrame) -> dict:
    x = train["delivery_time_min"].to_numpy()
    mean, s, n = x.mean(), x.std(ddof=1), len(x)
    half = 1.96 * s / np.sqrt(n)
    return {"mean": mean, "std": s, "n": n, "low": mean - half, "high": mean + half}
