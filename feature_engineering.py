"""
feature_engineering.py
Builds behavioral, time-based, and geo features from raw transactions
using Pandas + NumPy.
"""

import numpy as np
import pandas as pd


def haversine_distance(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in km between two lat/lon arrays."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    # ---- Time-based features ----
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = ((df["hour"] >= 0) & (df["hour"] <= 5)).astype(int)

    # Time since user's previous transaction (minutes)
    df["prev_timestamp"] = df.groupby("user_id")["timestamp"].shift(1)
    df["mins_since_last_txn"] = (
        (df["timestamp"] - df["prev_timestamp"]).dt.total_seconds() / 60
    )
    df["mins_since_last_txn"] = df["mins_since_last_txn"].fillna(df["mins_since_last_txn"].median())

    # Rolling transaction velocity: count of transactions by this user in last 1 hour
    df = df.set_index("timestamp")
    df["txn_count_last_1h"] = (
        df.groupby("user_id")["amount"]
        .rolling("1h", min_periods=1).count()
        .reset_index(level=0, drop=True)
    )
    df = df.reset_index()

    # ---- Behavioral / amount features ----
    user_stats = df.groupby("user_id")["amount"].agg(["mean", "std"]).rename(
        columns={"mean": "user_avg_amount", "std": "user_std_amount"}
    )
    user_stats["user_std_amount"] = user_stats["user_std_amount"].fillna(1.0).replace(0, 1.0)
    df = df.merge(user_stats, on="user_id", how="left")

    # Z-score: how many std deviations this transaction is from the user's normal spend
    df["amount_zscore"] = (df["amount"] - df["user_avg_amount"]) / df["user_std_amount"]
    df["amount_ratio_to_avg"] = df["amount"] / df["user_avg_amount"]

    # ---- Geo features ----
    df["prev_lat"] = df.groupby("user_id")["latitude"].shift(1)
    df["prev_lon"] = df.groupby("user_id")["longitude"].shift(1)
    df["distance_from_prev_km"] = haversine_distance(
        df["latitude"], df["longitude"],
        df["prev_lat"].fillna(df["latitude"]), df["prev_lon"].fillna(df["longitude"])
    )

    # ---- Merchant risk encoding ----
    high_risk_categories = {"crypto_exchange", "online_gaming", "jewelry"}
    df["is_high_risk_merchant"] = df["merchant_category"].isin(high_risk_categories).astype(int)

    df = df.drop(columns=["prev_timestamp", "prev_lat", "prev_lon"])
    return df


FEATURE_COLUMNS = [
    "amount", "hour", "day_of_week", "is_night", "mins_since_last_txn",
    "txn_count_last_1h", "amount_zscore", "amount_ratio_to_avg",
    "distance_from_prev_km", "is_high_risk_merchant"
]


if __name__ == "__main__":
    df = pd.read_csv("transactions.csv")
    feat_df = build_features(df)
    feat_df.to_csv("features.csv", index=False)
    print(feat_df[FEATURE_COLUMNS + ["is_fraud"]].describe())
