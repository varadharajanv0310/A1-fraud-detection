"""Synthetic transaction-fraud stream generator.

Stands in for the IEEE-CIS dataset (which needs Kaggle auth to download). Fraud
depends on a learnable combination of features, so a model reaches a solid AUC;
the generator can also produce a *drifted* stream (a key feature shifted +Nσ) to
exercise the drift monitor and retrain loop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES


def generate(n: int = 20000, seed: int = 0, drift_sigma: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    amount = np.exp(rng.normal(3.0, 1.0, n))  # log-normal amounts
    # a drifted stream shifts the amount distribution up by drift_sigma * std
    if drift_sigma:
        amount = amount * np.exp(drift_sigma * 1.0)
    amount_zscore = (np.log(amount) - 3.0) / 1.0
    txn_count_1h = rng.poisson(2.0, n).astype(float)
    avg_amount_24h = np.exp(rng.normal(3.0, 0.8, n))
    hour = rng.integers(0, 24, n).astype(float)
    is_foreign = (rng.random(n) < 0.12).astype(float)
    merchant_risk = rng.beta(2, 5, n)
    card_age_days = rng.integers(1, 2000, n).astype(float)

    X = np.column_stack([
        amount, amount_zscore, txn_count_1h, avg_amount_24h,
        hour, is_foreign, merchant_risk, card_age_days,
    ])

    # true fraud propensity: high amount z, foreign, high merchant risk, odd hours,
    # new cards -> more fraud
    logit = (
        -4.0
        + 0.9 * amount_zscore
        + 1.6 * is_foreign
        + 3.0 * merchant_risk
        + 0.5 * (txn_count_1h > 4)
        + 0.8 * ((hour < 5) | (hour > 22))
        - 0.0008 * card_age_days
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.random(n) < p).astype(int)

    df = pd.DataFrame(X, columns=FEATURES)
    df["is_fraud"] = is_fraud
    df["card_id"] = [f"card-{i % 3000:04d}" for i in rng.integers(0, 3000, n)]
    return df
