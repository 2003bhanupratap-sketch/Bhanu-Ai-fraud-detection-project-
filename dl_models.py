"""
dl_models.py
Deep Learning layer: Autoencoder anomaly detector.

Key idea: train the autoencoder ONLY on legitimate (non-fraud) transactions.
It learns to reconstruct "normal" patterns well. When a fraudulent transaction
is passed through, reconstruction error is high -> flagged as anomaly.
This catches fraud patterns that don't exist in the labeled training set.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from feature_engineering import FEATURE_COLUMNS

tf.random.set_seed(42)


def build_autoencoder(input_dim: int) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(16, activation="relu")(inputs)
    x = layers.Dense(8, activation="relu")(x)
    bottleneck = layers.Dense(4, activation="relu")(x)      # compressed representation
    x = layers.Dense(8, activation="relu")(bottleneck)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def train_autoencoder(df: pd.DataFrame, feature_cols=FEATURE_COLUMNS, epochs=30):
    scaler = StandardScaler()

    # Train ONLY on legit transactions - this is what makes it anomaly detection
    normal_df = df[df["is_fraud"] == 0][feature_cols]
    X_normal_scaled = scaler.fit_transform(normal_df)

    X_train, X_val = X_normal_scaled[:int(0.9 * len(X_normal_scaled))], \
                      X_normal_scaled[int(0.9 * len(X_normal_scaled)):]

    model = build_autoencoder(input_dim=len(feature_cols))
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=64,
        shuffle=True,
        verbose=0,
        callbacks=[early_stop],
    )

    print("=== Autoencoder (Deep Learning Anomaly Detector) ===")
    print(f"Final train loss: {history.history['loss'][-1]:.5f} | val loss: {history.history['val_loss'][-1]:.5f}")

    return model, scaler


def get_dl_anomaly_scores(df: pd.DataFrame, model, scaler, feature_cols=FEATURE_COLUMNS):
    """Reconstruction error -> normalized 0-1 anomaly risk score."""
    X_scaled = scaler.transform(df[feature_cols])
    reconstructions = model.predict(X_scaled, verbose=0)
    mse = np.mean(np.square(X_scaled - reconstructions), axis=1)

    # Normalize to 0-1
    risk_score = (mse - mse.min()) / (mse.max() - mse.min() + 1e-9)
    return risk_score


if __name__ == "__main__":
    df = pd.read_csv("features.csv")
    model, scaler = train_autoencoder(df)

    scores = get_dl_anomaly_scores(df, model, scaler)
    df["dl_anomaly_score"] = scores

    # Sanity check: fraud transactions should have higher average anomaly score
    print(f"\nAvg DL anomaly score - Fraud txns: {df[df.is_fraud==1]['dl_anomaly_score'].mean():.4f}")
    print(f"Avg DL anomaly score - Legit txns: {df[df.is_fraud==0]['dl_anomaly_score'].mean():.4f}")

    model.save("autoencoder_model.keras")
    import joblib
    joblib.dump(scaler, "dl_scaler.pkl")
    print("\nModel saved: autoencoder_model.keras, dl_scaler.pkl")
