

import pandas as pd
import numpy as np
import joblib

from data_generator import generate_transactions
from feature_engineering import build_features, FEATURE_COLUMNS
from ml_models import train_xgboost, train_isolation_forest, get_ml_fraud_scores
from dl_models import train_autoencoder, get_dl_anomaly_scores
from nlp_module import train_text_classifier, get_nlp_fraud_scores
from ensemble import compute_final_score, apply_risk_tier
from genai_explainer import explain_transaction, generate_daily_report


def run_pipeline():
    print("STEP 1: Generating transaction data...")
    raw_df = generate_transactions(n_users=500, n_transactions=20000, fraud_rate=0.012)
    raw_df.to_csv("transactions.csv", index=False)

    print("\nSTEP 2: Building features...")
    feat_df = build_features(raw_df)

    print("\nSTEP 3: Training ML models...")
    xgb_model, xgb_metrics = train_xgboost(feat_df)
    iso_model, _ = train_isolation_forest(feat_df)
    scored_df = get_ml_fraud_scores(feat_df, xgb_model, iso_model)

    print("\nSTEP 4: Training DL Autoencoder...")
    ae_model, scaler = train_autoencoder(feat_df)
    scored_df["dl_anomaly_score"] = get_dl_anomaly_scores(feat_df, ae_model, scaler)

    print("\nSTEP 5: Training NLP model...")
    nlp_model, vectorizer = train_text_classifier(raw_df)
    scored_df["nlp_fraud_score"] = get_nlp_fraud_scores(raw_df, nlp_model, vectorizer)

    print("\nSTEP 6: Computing ensemble final score...")
    scored_df = compute_final_score(scored_df)
    scored_df = apply_risk_tier(scored_df)

    print("\nRisk tier distribution:")
    print(scored_df["risk_tier"].value_counts())

    print("\nSTEP 7: Generating GenAI explanations for top 5 highest-risk transactions...")
    top_flagged = scored_df.sort_values("final_fraud_score", ascending=False).head(5)
    for _, row in top_flagged.iterrows():
        explanation = explain_transaction(row, use_llm=True)
        print(f"\n[{row['transaction_id']}] Score={row['final_fraud_score']:.3f}")
        print(f"  -> {explanation}")

    print("\nSTEP 8: Generating daily report...")
    report = generate_daily_report(scored_df, use_llm=True)
    print(report)

    # Save all artifacts for the Streamlit dashboard
    scored_df.to_csv("scored_transactions.csv", index=False)
    joblib.dump(xgb_model, "xgb_model.pkl")
    joblib.dump(iso_model, "iso_model.pkl")
    ae_model.save("autoencoder_model.keras")
    joblib.dump(scaler, "dl_scaler.pkl")
    joblib.dump(nlp_model, "nlp_model.pkl")
    joblib.dump(vectorizer, "nlp_vectorizer.pkl")

    print("\n✅ Pipeline complete. Artifacts saved. Run: streamlit run app.py")
    return scored_df


if __name__ == "__main__":
    run_pipeline()
