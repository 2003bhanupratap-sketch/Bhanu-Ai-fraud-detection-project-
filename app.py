"""
app.py
Streamlit dashboard for the fraud detection system.
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px



from genai_explainer import explain_transaction, generate_daily_report

st.set_page_config(page_title="AI Fraud Detection Dashboard", layout="wide")

st.title("🛡️ AI-Powered Financial Fraud Detection")
st.caption("ML + Deep Learning + NLP + GenAI ensemble fraud scoring system")


@st.cache_data
def load_data():
    return pd.read_csv("scored_transactions.csv")


try:
    df = load_data()
except FileNotFoundError:
    st.error("No scored data found. Run `python train_pipeline.py` first to generate scored_transactions.csv")
    st.stop()

# ---- Top KPIs ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Transactions", f"{len(df):,}")
col2.metric("Flagged High Risk", int((df["risk_tier"] == "HIGH").sum()))
col3.metric("Flagged Medium Risk", int((df["risk_tier"] == "MEDIUM").sum()))
col4.metric("Amount at Risk (HIGH)", f"₹{df[df.risk_tier=='HIGH']['amount'].sum():,.0f}")

st.divider()

# ---- Filters ----
with st.sidebar:
    st.header("Filters")
    risk_filter = st.multiselect("Risk Tier", options=["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
    merchant_filter = st.multiselect(
        "Merchant Category", options=sorted(df["merchant_category"].unique()), default=[]
    )
    min_amount = st.number_input("Min Amount", min_value=0, value=0)

filtered = df[df["risk_tier"].isin(risk_filter)]
if merchant_filter:
    filtered = filtered[filtered["merchant_category"].isin(merchant_filter)]
filtered = filtered[filtered["amount"] >= min_amount]

# ---- Charts ----
c1, c2 = st.columns(2)
with c1:
    st.subheader("Risk Tier Distribution")
    fig = px.pie(df, names="risk_tier", color="risk_tier",
                 color_discrete_map={"HIGH": "#D14343", "MEDIUM": "#E8A33D", "LOW": "#3E9B5C"})
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Fraud Score by Merchant Category")
    cat_avg = df.groupby("merchant_category")["final_fraud_score"].mean().sort_values(ascending=False)
    fig2 = px.bar(cat_avg, orientation="h", labels={"value": "Avg Fraud Score", "merchant_category": ""})
    st.plotly_chart(fig2, use_container_width=True)

st.subheader(f"Flagged Transactions ({len(filtered)})")
display_cols = ["transaction_id", "user_id", "amount", "merchant_category",
                 "hour", "final_fraud_score", "risk_tier", "description"]
st.dataframe(
    filtered[display_cols].sort_values("final_fraud_score", ascending=False),
    use_container_width=True, height=350
)

st.divider()

# ---- GenAI Explainability ----
st.subheader("🤖 GenAI Fraud Explanation")
txn_options = filtered.sort_values("final_fraud_score", ascending=False)["transaction_id"].tolist()

if txn_options:
    selected_txn = st.selectbox("Select a transaction to explain", txn_options)
    if st.button("Generate Explanation"):
        row = df[df["transaction_id"] == selected_txn].iloc[0]
        with st.spinner("Asking GenAI analyst copilot..."):
            explanation = explain_transaction(row, use_llm=True)
        st.info(explanation)
else:
    st.write("No transactions match the current filters.")

st.divider()

# ---- Daily Report ----
st.subheader("📋 Daily Fraud Report (GenAI Generated)")
if st.button("Generate Today's Report"):
    with st.spinner("Generating report..."):
        report = generate_daily_report(df, use_llm=True)
    st.success(report)

st.caption("Note: Set ANTHROPIC_API_KEY environment variable to enable live GenAI explanations. "
           "Falls back to rule-based explanations otherwise.")
