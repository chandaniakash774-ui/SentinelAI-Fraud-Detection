import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    print("Preprocessing data...")
    # Amount needs to be scaled
    scaler = StandardScaler()
    
    if 'Amount' in df.columns:
        df['Amount'] = scaler.fit_transform(df[['Amount']])
        
        # Save scaler for API to use
        model_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'model', 'artifacts')
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    
    # We removed 'Time' because the OpenML version doesn't have it
    
    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X.fillna(0, inplace=True)
    
    return X, y

def train_models():
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'creditcard.csv')
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = load_data(data_path)
    X, y = preprocess_data(df)
    
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Applying SMOTE to training data...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    print("Training XGBoost...")
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb.fit(X_train_res, y_train_res)
    
    print("\n--- XGBoost Evaluation ---")
    y_pred_xgb = xgb.predict(X_test)
    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred_xgb))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_xgb):.4f}")
    
    model_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'model', 'artifacts')
    os.makedirs(model_dir, exist_ok=True)
    
    joblib.dump(xgb, os.path.join(model_dir, 'xgboost_fraud_model.pkl'))
    
    # Save feature names to ensure order consistency
    feature_names = list(X.columns)
    joblib.dump(feature_names, os.path.join(model_dir, 'feature_names.pkl'))
    
    print(f"\nModel and feature names saved to {model_dir}")

if __name__ == "__main__":
    train_models()
