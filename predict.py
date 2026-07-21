import joblib
import pandas as pd
from utils import get_cluster_labels, NUMERICAL_COLS, CATEGORICAL_COLS

def load_artifacts():
    preprocessor = joblib.load("models/preprocessor.pkl")
    kmeans = joblib.load("models/kmeans.pkl")
    rf = joblib.load("models/random_forest.pkl")
    return preprocessor, kmeans, rf

def predict_single_customer(input_dict: dict):
    preprocessor, kmeans, rf = load_artifacts()
    df_input = pd.DataFrame([input_dict])
    X_proc = preprocessor.transform(df_input[NUMERICAL_COLS + CATEGORICAL_COLS])
    
    cluster_id = int(kmeans.predict(X_proc)[0])
    churn_prob = float(rf.predict_proba(X_proc)[0][1])
    churn_pred = "Yes" if churn_prob >= 0.5 else "No"
    
    return {
        "Cluster_ID": cluster_id,
        "Segment_Name": get_cluster_labels().get(cluster_id, f"Cluster {cluster_id}"),
        "Churn_Prediction": churn_pred,
        "Churn_Probability": round(churn_prob * 100, 2)
    }
