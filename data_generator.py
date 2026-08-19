"""
data_generator.py
Generates synthetic financial transaction data with realistic fraud patterns.

"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "fuel", "restaurant", "travel",
    "jewelry", "online_gaming", "crypto_exchange", "utility_bill", "pharmacy"
]

# Text templates used for the NLP layer (merchant notes / txn descriptions)
NORMAL_DESC_TEMPLATES = [
    "payment to {merchant} store purchase",
    "monthly {merchant} subscription renewal",
    "grocery bill paid at {merchant}",
    "utility payment {merchant} services",
    "dining at {merchant} restaurant",
]

SUSPICIOUS_DESC_TEMPLATES = [
    "urgent wire transfer request verify account immediately",
    "gift card purchase {merchant} unusual large amount",
    "crypto transfer {merchant} unverified wallet",
    "refund claim {merchant} account suspended act now",
    "third party transfer {merchant} outside normal pattern",
]


def _random_timestamp(start, end):
    delta = end - start
    return start + timedelta(seconds=np.random.randint(0, int(delta.total_seconds())))


def generate_transactions(n_users=500, n_transactions=20000, fraud_rate=0.012):
    """
    Generates a synthetic transaction dataset.
    Returns a DataFrame with structured features + a free-text 'description' column.
    """
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2025, 6, 30)

    user_ids = np.arange(1, n_users + 1)
    # Each user has a "home" location and average spend behavior
    user_profiles = {
        uid: {
            "home_lat": np.random.uniform(8.0, 35.0),   # rough India lat range
            "home_lon": np.random.uniform(68.0, 97.0),  # rough India lon range
            "avg_amount": np.random.uniform(300, 5000),
            "std_amount": np.random.uniform(50, 800),
        }
        for uid in user_ids
    }

    n_fraud = int(n_transactions * fraud_rate)
    n_normal = n_transactions - n_fraud

    rows = []

    # ---- Normal transactions ----
    for _ in range(n_normal):
        uid = np.random.choice(user_ids)
        profile = user_profiles[uid]
        amount = max(10, np.random.normal(profile["avg_amount"], profile["std_amount"]))
        ts = _random_timestamp(start_date, end_date)
        merchant_cat = np.random.choice(MERCHANT_CATEGORIES, p=[0.25, 0.12, 0.15, 0.18, 0.1, 0.03, 0.05, 0.02, 0.08, 0.02])
        lat = profile["home_lat"] + np.random.normal(0, 0.3)
        lon = profile["home_lon"] + np.random.normal(0, 0.3)
        desc = np.random.choice(NORMAL_DESC_TEMPLATES).format(merchant=merchant_cat)

        rows.append({
            "user_id": uid, "timestamp": ts, "amount": round(amount, 2),
            "merchant_category": merchant_cat, "latitude": lat, "longitude": lon,
            "description": desc, "is_fraud": 0
        })

    # ---- Fraudulent transactions (distinct patterns) ----
    for _ in range(n_fraud):
        uid = np.random.choice(user_ids)
        profile = user_profiles[uid]
        pattern = np.random.choice(["high_amount", "odd_location", "odd_time", "rapid_fire"])

        if pattern == "high_amount":
            amount = profile["avg_amount"] * np.random.uniform(8, 25)
            lat, lon = profile["home_lat"], profile["home_lon"]
            ts = _random_timestamp(start_date, end_date)
        elif pattern == "odd_location":
            amount = profile["avg_amount"] * np.random.uniform(1, 3)
            lat = profile["home_lat"] + np.random.uniform(5, 15) * np.random.choice([-1, 1])
            lon = profile["home_lon"] + np.random.uniform(5, 15) * np.random.choice([-1, 1])
            ts = _random_timestamp(start_date, end_date)
        elif pattern == "odd_time":
            amount = profile["avg_amount"] * np.random.uniform(2, 6)
            lat, lon = profile["home_lat"], profile["home_lon"]
            ts = _random_timestamp(start_date, end_date)
            ts = ts.replace(hour=np.random.randint(1, 5))  # 1am-5am
        else:  # rapid_fire
            amount = profile["avg_amount"] * np.random.uniform(1, 4)
            lat, lon = profile["home_lat"], profile["home_lon"]
            ts = _random_timestamp(start_date, end_date)

        merchant_cat = np.random.choice(["crypto_exchange", "online_gaming", "jewelry", "electronics"])
        desc = np.random.choice(SUSPICIOUS_DESC_TEMPLATES).format(merchant=merchant_cat)

        rows.append({
            "user_id": uid, "timestamp": ts, "amount": round(amount, 2),
            "merchant_category": merchant_cat, "latitude": lat, "longitude": lon,
            "description": desc, "is_fraud": 1
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["transaction_id"] = ["TXN" + str(i).zfill(7) for i in range(len(df))]
    return df


if __name__ == "__main__":
    df = generate_transactions()
    df.to_csv("transactions.csv", index=False)
    print(f"Generated {len(df)} transactions | Fraud: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
    print(df.head())
