# AI-Powered Financial Fraud Detection System

A multi-layered fraud detection pipeline combining **Machine Learning**, **Deep Learning**, **NLP**, and **Generative AI**.

## Architecture

```
Raw Transactions → Feature Engineering (Pandas/NumPy)
        │
        ├── ML Layer:        XGBoost (supervised) + Isolation Forest (unsupervised)
        ├── DL Layer:        Autoencoder (reconstruction-error anomaly detection)
        ├── NLP Layer:       TF-IDF + Naive Bayes on transaction descriptions
        │
        └── Ensemble → Final Fraud Score → Risk Tier (LOW/MEDIUM/HIGH)
                │
                └── GenAI Layer (Claude API): explanations + daily reports
                        │
                        └── Streamlit Dashboard
```

## Files

| File | Purpose |
|---|---|
| `data_generator.py` | Generates synthetic transaction data with realistic fraud patterns |
| `feature_engineering.py` | Time/behavioral/geo feature engineering (Pandas + NumPy) |
| `ml_models.py` | XGBoost classifier + Isolation Forest anomaly detector |
| `dl_models.py` | Autoencoder (TensorFlow/Keras) for deep anomaly detection |
| `nlp_module.py` | TF-IDF + Naive Bayes text classifier on transaction descriptions |
| `genai_explainer.py` | LLM-powered explainability + report generation (Claude API) |
| `ensemble.py` | Combines all scores into final weighted fraud probability |
| `train_pipeline.py` | Runs the full pipeline end-to-end |
| `app.py` | Streamlit analyst dashboard |

## Setup

```bash
pip install -r requirements.txt

# Optional: enable live GenAI explanations (falls back to rule-based text without it)
export ANTHROPIC_API_KEY="your-key-here"
```

## Run

```bash
# 1. Train everything and generate scored_transactions.csv
python train_pipeline.py

# 2. Launch the dashboard
streamlit run app.py
```

## Swapping in Real Data

Replace `data_generator.py`'s output with a real dataset, e.g. the
[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud).
Your CSV needs these columns at minimum: `user_id, timestamp, amount, merchant_category,
latitude, longitude, description, is_fraud`. If your real data has no `description` text,
either drop the NLP layer or generate description text from merchant/transaction metadata.

## Key Design Decisions

- **PR-AUC over Accuracy**: fraud is a ~1% minority class — accuracy is meaningless here.
- **SMOTE** on the training set only, never on test data (avoids leakage).
- **Autoencoder trained only on legit transactions** — this makes it a true anomaly detector
  that can catch fraud patterns never seen in labeled training data.
- **Weighted ensemble** (`ensemble.py`) — upgrade to a stacked meta-classifier once you have
  enough validated fraud data to tune it properly.
- **GenAI layer has a safe fallback** — the whole pipeline runs even without an API key, using
  rule-based explanations, so the dashboard never breaks in a demo/offline setting.
