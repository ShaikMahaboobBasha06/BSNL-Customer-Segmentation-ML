import os
import pandas as pd

NUMERICAL_COLS = ['Tenure_Months', 'MonthlyCharges', 'TotalCharges']
CATEGORICAL_COLS = [
    'Gender', 'SeniorCitizen', 'Partner', 'Dependents', 
    'PhoneService', 'InternetService', 'Contract', 'PaymentMethod', 
    'PaperlessBilling', 'StreamingTV', 'StreamingMovies', 
    'TechSupport', 'OnlineSecurity', 'OnlineBackup', 
    'DeviceProtection', 'MultipleLines'
]
TARGET_COL = 'Churn'

def load_data(filepath: str) -> pd.DataFrame:
    if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        return pd.read_excel(filepath)
    return pd.read_csv(filepath)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in NUMERICAL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df[NUMERICAL_COLS] = df[NUMERICAL_COLS].fillna(df[NUMERICAL_COLS].median())
    return df

def get_cluster_labels():
    return {
        0: "High-Value Loyalists",
        1: "Budget / Basic Users",
        2: "At-Risk Streamers",
        3: "New / Short-Tenure Subscribers"
    }
