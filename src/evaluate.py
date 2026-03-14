# src/evaluate.py
"""
Run 5-fold stratified cross-validation on the saved pipeline,
show cross-val accuracy, classification report (CV predictions),
confusion matrix, and ROC AUC (via cross-val predicted probabilities).
Run:
    .venv\Scripts\python.exe src\evaluate.py
"""
import os
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "raw", "Student-Pass-Fail-Data.csv")
MODEL_PATH = os.path.join(ROOT, "models", "pipe_lr.joblib")

# columns used in training (must match train.py)
NUMERIC_FEATURES = [
    "attendance_pct",
    "homework_pct",
    "midterm_score",
    "study_hours_per_week",
]
TARGET_COL = "pass"

def main():
    print("Loading data and pipeline...")
    df = pd.read_csv(DATA_PATH).dropna()
    X = df[NUMERIC_FEATURES]
    y = df[TARGET_COL].astype(int)

    pipeline = joblib.load(MODEL_PATH)  # pipeline object (preprocessor+classifier)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Cross-validated accuracy (scoring via estimator refit internally)
    acc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"Cross-val accuracy: mean={acc_scores.mean():.4f} std={acc_scores.std():.4f}")

    # Get cross-validated predictions and probabilities
    preds = cross_val_predict(pipeline, X, y, cv=cv)
    try:
        probas = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    except Exception:
        probas = None

    print("\nClassification report (CV predictions):")
    print(classification_report(y, preds))

    print("Confusion matrix (CV predictions):")
    print(confusion_matrix(y, preds))

    if probas is not None:
        auc = roc_auc_score(y, probas)
        print(f"\nCross-val ROC AUC: {auc:.4f}")
    else:
        print("\nNo predict_proba available to compute ROC AUC.")

    # show class balance
    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution (full dataset):", dict(zip(unique, counts)))

if __name__ == "__main__":
    main()