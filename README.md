# SentinelAI - Production-Ready Fraud Detection System

SentinelAI is an end-to-end fraud detection system that predicts fraudulent financial transactions in real-time. It leverages advanced Machine Learning techniques tailored for imbalanced data, and is designed to act as a live security layer.

## Architecture
- **Model Training:** XGBoost and Random Forest, using SMOTE to handle class imbalance.
- **Serving layer:** FastAPI providing low-latency scoring for individual transactions or batches.
- **Monitoring:** Evidently AI tracks data drift in the incoming transactions to ensure the model stays reliable.
- **Dashboard:** A Streamlit interface simulating live transaction submission and scoring.

## Setup Instructions
1. Initialize the virtual environment and install dependencies:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Fetch the dataset and train the model:
   ```bash
   python src/model/fetch_data.py
   python src/model/train.py
   ```
3. Start the FastAPI server:
   ```bash
   uvicorn src.api.main:app --reload
   ```
4. Start the Streamlit Dashboard (in a new terminal):
   ```bash
   streamlit run src/dashboard/app.py
   ```
5. Run the monitoring script to generate data drift reports:
   ```bash
   python src/monitoring/monitor.py
   ```
