# src/compare_models.py
"""
Compare LogisticRegression vs RandomForest via cross-validation.
Run:
    .venv\Scripts\python.exe src\compare_models.py
"""
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "raw", "Student-Pass-Fail-Data.csv")

NUMERIC_FEATURES = [
    "attendance_pct",
    "homework_pct",
    "midterm_score",
    "study_hours_per_week",
]
TARGET_COL = "pass"

def main():
    df = pd.read_csv(DATA_PATH).dropna()
    X = df[NUMERIC_FEATURES]
    y = df[TARGET_COL].astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Recreate a simple pipeline for logistic and RF (use same preprocessing you used before)
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import ColumnTransformer

    numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    preprocessor = ColumnTransformer([("num", numeric_transformer, NUMERIC_FEATURES)], remainder="drop")

    pipe_log = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    pipe_rf = Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))])

    for name, pipe in [("LogisticRegression", pipe_log), ("RandomForest", pipe_rf)]:
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        print(f"{name} — accuracy mean: {scores.mean():.4f}, std: {scores.std():.4f}")
        # Train Random Forest on full dataset
        print("\nTraining Random Forest on full dataset...")

        pipe_rf.fit(X, y)

        model_path = os.path.join(ROOT, "models", "pipe_rf.joblib")
        joblib.dump(pipe_rf, model_path)

        print(f"Random Forest model saved to: {model_path}")

if __name__ == "__main__":
    main()

