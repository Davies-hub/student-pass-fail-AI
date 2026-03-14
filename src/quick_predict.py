# src/quick_predict.py
"""
Load saved pipeline and run a couple of example predictions.
Run:
    .venv\Scripts\python.exe src\quick_predict.py
"""
import os, joblib, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "models", "pipe_lr.joblib")

NUMERIC_FEATURES = ["attendance_pct","homework_pct","midterm_score","study_hours_per_week"]

pipe = joblib.load(MODEL_PATH)
print("Loaded pipeline:", MODEL_PATH)

# Example: single new student(s) — values follow the column order
samples = pd.DataFrame([
    {"attendance_pct": 90, "homework_pct": 88, "midterm_score": 85, "study_hours_per_week": 11},
    {"attendance_pct": 50, "homework_pct": 40, "midterm_score": 55, "study_hours_per_week": 3},
])

print("Samples:")
print(samples)
preds = pipe.predict(samples)
print("\nPredictions (0=fail,1=pass):", preds)
if hasattr(pipe, "predict_proba"):
    print("Probabilities (pos class):", pipe.predict_proba(samples)[:, 1])