import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from utils import load_data, clean_data, NUMERICAL_COLS, CATEGORICAL_COLS, TARGET_COL

def train():
    data_path = os.path.join("dataset", "BSNL_Telecom_Customer_Dataset.xlsx")
    df = load_data(data_path)
    df = clean_data(df)

    X = df[NUMERICAL_COLS + CATEGORICAL_COLS]
    y = df[TARGET_COL].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_COLS),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS)
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    # 1. K-Means
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(X_processed)

    # 2. Random Forest
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Save artifacts
    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, "models/preprocessor.pkl")
    joblib.dump(kmeans, "models/kmeans.pkl")
    joblib.dump(rf, "models/random_forest.pkl")
    print("🎉 Trained & Saved model artifacts successfully!")

if __name__ == "__main__":
    train()
