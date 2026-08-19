"""
ensemble.py
Combines scores from all layers (ML supervised, ML unsupervised, DL autoencoder,
NLP text) into a single final fraud probability using a weighted ensemble.

Weights can later be replaced with a trained meta-classifier (stacking) once
you have enough labeled data to validate weight choices properly.
"""

import pandas as pd
import numpy as np

DEFAULT_WEIGHTS = {
    "ml_supervised_score": 0.40,   # most reliable when labels exist
    "ml_anomaly_score": 0.20,      # catches novel patterns
    "dl_anomaly_score": 0.20,      # catches novel patterns (sequence/structure)
    "nlp_fraud_score": 0.20,       # text-based signal
}


def compute_final_score(df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    weights = weights or DEFAULT_WEIGHTS
    df = df.copy()

    df["final_fraud_score"] = sum(
        df[col] * w for col, w in weights.items() if col in df.columns
    )
    # normalize to 0-1 in case weights don't sum to 1 or some columns missing
    total_weight = sum(w for col, w in weights.items() if col in df.columns)
    df["final_fraud_score"] = df["final_fraud_score"] / total_weight

    return df


def apply_risk_tier(df: pd.DataFrame,
                     low_threshold=0.3, high_threshold=0.65) -> pd.DataFrame:
    df = df.copy()

    def tier(score):
        if score >= high_threshold:
            return "HIGH"
        elif score >= low_threshold:
            return "MEDIUM"
        return "LOW"

    df["risk_tier"] = df["final_fraud_score"].apply(tier)
    return df
