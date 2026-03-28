import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# Configure dashboard
st.set_page_config(page_title="SentinelAI Dashboard", layout="wide", page_icon="🛡️")

st.title("🛡️ SentinelAI: Live Fraud Detection Dashboard")
st.markdown("Monitor and score transactions in real-time.")

# Load Model Artifacts
@st.cache_resource
def load_artifacts():
    artifacts_dir = os.path.join(os.path.dirname(__file__), '..', 'model', 'artifacts')
    model_path = os.path.join(artifacts_dir, 'xgboost_fraud_model.pkl')
    scaler_path = os.path.join(artifacts_dir, 'scaler.pkl')
    features_path = os.path.join(artifacts_dir, 'feature_names.pkl')
    
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        feature_names = joblib.load(features_path)
        return model, scaler, feature_names
    except Exception as e:
        return None, None, None

model, scaler, feature_names = load_artifacts()

if model is None:
    st.error("Model artifacts not found. Please train the model first.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Simulate Transaction")
    st.markdown("Click the button below to generate a random transaction and score it using the local SentinelAI model.")
    
    if st.button("Generate & Score Transaction", type="primary"):
        # Generate random transaction for demo
        features = {}
        # OpenML creditcard dataset does NOT have 'Time'. Only V1..V28 and Amount.
        for i in range(1, 29):
            features[f'V{i}'] = float(np.random.randn())
        features['Amount'] = float(np.random.uniform(1.0, 5000.0))
        
        if model is None:
            st.error("Cannot score transaction: Model not loaded.")
        else:
            with st.spinner("Scoring transaction locally..."):
                try:
                    df = pd.DataFrame([features])[feature_names]
                    
                    if 'Amount' in df.columns:
                        df['Amount'] = scaler.transform(df[['Amount']])
                    
                    prob = model.predict_proba(df)[0, 1]
                    prediction = int(model.predict(df)[0])
                    
                    result = {
                        "fraud_probability": round(float(prob), 4),
                        "is_fraud": bool(prediction),
                        "risk_level": "High" if prob > 0.5 else "Low"
                    }
                    
                    st.session_state['latest_result'] = result
                    st.session_state['latest_features'] = features
                except Exception as e:
                    st.error(f"Inference failed: {e}")

with col2:
    st.subheader("Transaction Analysis")
    if 'latest_result' in st.session_state:
        res = st.session_state['latest_result']
        
        if res['is_fraud']:
            st.error(f"🚨 FRAUD DETECTED 🚨\n\nProbability: {res['fraud_probability']:.2%}")
        else:
            st.success(f"✅ LEGITIMATE TRANSACTION\n\nProbability of Fraud: {res['fraud_probability']:.2%}")
        
        st.json(res)
        
        with st.expander("View Transaction Features"):
            st.json(st.session_state['latest_features'])
    else:
        st.info("Awaiting transaction data...")

st.markdown("---")
st.subheader("Evidently AI Monitoring (Drift)")
st.markdown("Model and data drift reports will appear here once monitoring is active and sufficient traffic is received.")
