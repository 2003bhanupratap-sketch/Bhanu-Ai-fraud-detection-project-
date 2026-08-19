

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Keyword-based heuristic risk lexicon (fraud/phishing/urgency language)
HIGH_RISK_KEYWORDS = [
    "urgent", "verify account", "immediately", "act now", "suspended",
    "wire transfer", "unverified wallet", "gift card", "refund claim",
    "third party", "unusual large amount", "outside normal pattern"
]


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def keyword_risk_score(text: str) -> float:
    """Fast heuristic score (0-1) based on presence of high-risk phrases. No training needed."""
    text = text.lower()
    hits = sum(1 for kw in HIGH_RISK_KEYWORDS if kw in text)
    return min(1.0, hits / 3.0)  # cap at 1.0, 3+ keyword hits = max risk


def train_text_classifier(df: pd.DataFrame):
    """Supervised TF-IDF + Naive Bayes classifier on transaction descriptions."""
    texts = df["description"].apply(clean_text)
    labels = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print("=== NLP Text Classifier (TF-IDF + Naive Bayes) ===")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    return model, vectorizer


def get_nlp_fraud_scores(df: pd.DataFrame, model=None, vectorizer=None) -> np.ndarray:
    """
    Combines the trained NB model's probability with the keyword heuristic.
    If model/vectorizer not provided, falls back to pure keyword heuristic
    (useful for cold-start / unlabeled description text).
    """
    keyword_scores = df["description"].apply(keyword_risk_score).values

    if model is not None and vectorizer is not None:
        texts = df["description"].apply(clean_text)
        X_vec = vectorizer.transform(texts)
        model_scores = model.predict_proba(X_vec)[:, 1]
        # blend: trust the trained model more, keyword score as a floor/booster
        combined = 0.7 * model_scores + 0.3 * keyword_scores
        return combined

    return keyword_scores


if __name__ == "__main__":
    df = pd.read_csv("transactions.csv")
    model, vectorizer = train_text_classifier(df)

    scores = get_nlp_fraud_scores(df, model, vectorizer)
    df["nlp_fraud_score"] = scores

    print(f"\nAvg NLP score - Fraud txns: {df[df.is_fraud==1]['nlp_fraud_score'].mean():.4f}")
    print(f"Avg NLP score - Legit txns: {df[df.is_fraud==0]['nlp_fraud_score'].mean():.4f}")

    import joblib
    joblib.dump(model, "nlp_model.pkl")
    joblib.dump(vectorizer, "nlp_vectorizer.pkl")
    print("\nModel saved: nlp_model.pkl, nlp_vectorizer.pkl")
