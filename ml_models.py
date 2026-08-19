"""
ml_models.py
Classical ML layer:
  1. XGBoost - supervised fraud classifier (uses labels)
  2. Isolation Forest - unsupervised anomaly detector (no labels needed,
     catches novel fraud patterns the supervised model has never seen)
Handles class imbalance with SMOTE.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve, auc
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

from feature_engineering import FEATURE_COLUMNS


def train_xgboost(df: pd.DataFrame, feature_cols=FEATURE_COLUMNS, test_size=0.2):
    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    # Fix class imbalance (fraud is ~1% of data) with SMOTE on training set only
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train_res, y_train_res)

    # Evaluate with the RIGHT metrics for imbalanced fraud data
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba > 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)

    print("=== XGBoost Supervised Model ===")
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    return model, {"roc_auc": roc_auc, "pr_auc": pr_auc}


def train_isolation_forest(df: pd.DataFrame, feature_cols=FEATURE_COLUMNS, contamination=0.012):
    """Unsupervised - trains WITHOUT using fraud labels, catches unseen fraud patterns."""
    X = df[feature_cols]
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)

    # anomaly score: lower (more negative) = more anomalous. Convert to 0-1 risk score.
    raw_scores = model.score_samples(X)
    risk_score = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())

    print("=== Isolation Forest (Unsupervised) ===")
    print(f"Flagged {int(model.predict(X).tolist().count(-1))} anomalies out of {len(X)} transactions")

    return model, risk_score


def get_ml_fraud_scores(df: pd.DataFrame, xgb_model, iso_model, feature_cols=FEATURE_COLUMNS):
    """Returns a DataFrame with ml_supervised_score and ml_anomaly_score columns."""
    X = df[feature_cols]
    supervised_score = xgb_model.predict_proba(X)[:, 1]

    raw_scores = iso_model.score_samples(X)
    anomaly_score = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9)

    out = df.copy()
    out["ml_supervised_score"] = supervised_score
    out["ml_anomaly_score"] = anomaly_score
    return out


if __name__ == "__main__":
    df = pd.read_csv("features.csv")
    xgb_model, xgb_metrics = train_xgboost(df)
    iso_model, iso_scores = train_isolation_forest(df)

    joblib.dump(xgb_model, "xgb_model.pkl")
    joblib.dump(iso_model, "iso_model.pkl")
    print("\nModels saved: xgb_model.pkl, iso_model.pkl")
