# src/train.py
"""
Train a student pass/fail classifier and save the preprocessing+model pipeline.
Usage:
    .venv\Scripts\python.exe src\train.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# --- Paths --------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "raw", "Student-Pass-Fail-Data.csv")
OUT_PATH = os.path.join(ROOT, "models")
OUT_FILE = os.path.join(OUT_PATH, "pipe_lr.joblib")

# --- Configuration: column names ---------------------------------
ID_COL = "student_id"                # identifier column to drop
TARGET_COL = "pass"                 # explicit target column name
NUMERIC_FEATURES = [
    "attendance_pct",
    "homework_pct",
    "midterm_score",
    "study_hours_per_week",
]

# --- Helpers -----------------------------------------------------
def load_data(path):
    """Load CSV into a DataFrame and basic validation."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found at {path}")
    df = pd.read_csv(path)
    return df

def build_pipeline(numeric_features):
    """
    Construct a sklearn Pipeline that:
      - imputes missing values for numeric columns
      - scales numeric features
      - fits a LogisticRegression classifier
    The full pipeline returned applies preprocessing then model.
    """
    # Numeric preprocessing: fill missing with median, then scale
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            # If you had categorical features, add an ("cat", OneHotEncoder(), cat_features) transformer here.
        ],
        remainder="drop",  # drop any columns not specified
    )

    # Full pipeline: preprocessor -> classifier
    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    return clf

def train(df):
    """Preprocess DataFrame, split, train pipeline, and evaluate."""
    # 1) Drop identifier column if present
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # 2) Ensure target exists
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {df.columns.tolist()}")

    # 3) Split into X and y
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    # 4) Keep only numeric features we expect (ignore unexpected columns)
    X = X[NUMERIC_FEATURES]

    # 5) Train/test split (stratify preserves class ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6) Build and fit pipeline
    pipeline = build_pipeline(NUMERIC_FEATURES)
    pipeline.fit(X_train, y_train)

    # 7) Evaluate
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    return pipeline, acc, report, cm

def main():
    print("Loading data from:", DATA_PATH)
    df = load_data(DATA_PATH)
    print("Raw shape:", df.shape)
    print("Columns:", df.columns.tolist())

    pipeline, acc, report, cm = train(df)

    print(f"\nTest accuracy: {acc:.4f}")
    print("\nClassification report:\n", report)
    print("\nConfusion matrix:\n", cm)

    # Save pipeline
    os.makedirs(OUT_PATH, exist_ok=True)
    joblib.dump(pipeline, OUT_FILE)
    print("\nSaved pipeline to:", OUT_FILE)

if __name__ == "__main__":
    main()