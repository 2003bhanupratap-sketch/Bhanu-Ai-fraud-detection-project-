"""
genai_explainer.py
GenAI layer - uses an LLM (Anthropic Claude API) to:
  1. Explain WHY a transaction was flagged, in plain English, for fraud analysts
  2. Generate a daily fraud-trend summary report

Requires ANTHROPIC_API_KEY environment variable to be set.
Falls back to a rule-based template explanation if no API key is available,
so the pipeline never breaks in a demo/offline setting.
"""

import os
import json
import pandas as pd

try:
    import anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False


def _rule_based_explanation(row: pd.Series) -> str:
    """Fallback explanation generator (no API key needed)."""
    reasons = []
    if row.get("amount_zscore", 0) > 2:
        reasons.append(f"amount is {row['amount_zscore']:.1f} std deviations above the user's usual spend")
    if row.get("distance_from_prev_km", 0) > 500:
        reasons.append(f"location is {row['distance_from_prev_km']:.0f} km from the previous transaction")
    if row.get("is_night", 0) == 1:
        reasons.append("transaction occurred late at night (12am-5am)")
    if row.get("is_high_risk_merchant", 0) == 1:
        reasons.append(f"merchant category '{row.get('merchant_category', 'unknown')}' is high-risk")
    if row.get("nlp_fraud_score", 0) > 0.5:
        reasons.append("transaction description contains suspicious/urgent language")
    if row.get("txn_count_last_1h", 0) > 3:
        reasons.append(f"{int(row['txn_count_last_1h'])} transactions occurred in the last hour (rapid-fire pattern)")

    if not reasons:
        reasons.append("combined ML/DL anomaly scores exceeded the fraud threshold")

    return f"Flagged with {row.get('final_fraud_score', 0)*100:.1f}% risk score. Key signals: " + "; ".join(reasons) + "."


def explain_transaction(row: pd.Series, use_llm: bool = True) -> str:
    """
    Generates a human-readable explanation for why a transaction was flagged.
    Uses Claude API if available + use_llm=True, else falls back to rule-based text.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not (use_llm and _ANTHROPIC_AVAILABLE and api_key):
        return _rule_based_explanation(row)

    client = anthropic.Anthropic(api_key=api_key)

    txn_summary = {
        "amount": row.get("amount"),
        "merchant_category": row.get("merchant_category"),
        "hour": row.get("hour"),
        "amount_zscore_vs_user_avg": round(row.get("amount_zscore", 0), 2),
        "distance_from_prev_txn_km": round(row.get("distance_from_prev_km", 0), 1),
        "txns_in_last_hour": row.get("txn_count_last_1h"),
        "ml_supervised_score": round(row.get("ml_supervised_score", 0), 3),
        "ml_anomaly_score": round(row.get("ml_anomaly_score", 0), 3),
        "dl_anomaly_score": round(row.get("dl_anomaly_score", 0), 3),
        "nlp_fraud_score": round(row.get("nlp_fraud_score", 0), 3),
        "final_fraud_score": round(row.get("final_fraud_score", 0), 3),
        "description": row.get("description"),
    }

    prompt = f"""You are a fraud analyst assistant. Given this flagged transaction's data,
write a 2-3 sentence plain-English explanation for a human analyst of WHY this
transaction looks suspicious. Be specific and reference the actual numbers. No preamble.

Transaction data:
{json.dumps(txn_summary, indent=2)}
"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        return _rule_based_explanation(row) + f" (LLM explanation unavailable: {e})"


def generate_daily_report(df: pd.DataFrame, use_llm: bool = True) -> str:
    """Generates a summary fraud report for a batch of transactions."""
    flagged = df[df["final_fraud_score"] > 0.5]
    stats = {
        "total_transactions": len(df),
        "flagged_transactions": len(flagged),
        "flagged_rate_pct": round(len(flagged) / max(len(df), 1) * 100, 2),
        "total_amount_at_risk": round(flagged["amount"].sum(), 2),
        "top_merchant_categories_flagged": flagged["merchant_category"].value_counts().head(3).to_dict(),
        "avg_risk_score_flagged": round(flagged["final_fraud_score"].mean(), 3) if len(flagged) else 0,
    }

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not (use_llm and _ANTHROPIC_AVAILABLE and api_key):
        return (
            f"Daily Fraud Report\n"
            f"- Total transactions analyzed: {stats['total_transactions']}\n"
            f"- Flagged as high-risk: {stats['flagged_transactions']} ({stats['flagged_rate_pct']}%)\n"
            f"- Total amount at risk: ₹{stats['total_amount_at_risk']:,}\n"
            f"- Top flagged merchant categories: {stats['top_merchant_categories_flagged']}\n"
            f"- Average risk score of flagged transactions: {stats['avg_risk_score_flagged']}\n"
        )

    client = anthropic.Anthropic(api_key=api_key)
    prompt = f"""Write a concise daily fraud monitoring report (4-5 sentences) for a bank's
fraud operations team based on this data. Professional tone, no preamble, no headers.

{json.dumps(stats, indent=2)}
"""
    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        return f"LLM report generation failed ({e}). Raw stats: {json.dumps(stats, indent=2)}"


if __name__ == "__main__":
    # Demo with fallback (no API key required to test)
    df = pd.read_csv("features.csv")
    df["ml_supervised_score"] = 0.9
    df["ml_anomaly_score"] = 0.8
    df["dl_anomaly_score"] = 0.85
    df["nlp_fraud_score"] = 0.7
    df["final_fraud_score"] = 0.85

    sample_fraud_row = df[df["is_fraud"] == 1].iloc[0]
    print("=== Sample Explanation ===")
    print(explain_transaction(sample_fraud_row, use_llm=True))

    print("\n=== Sample Daily Report ===")
    print(generate_daily_report(df, use_llm=True))

