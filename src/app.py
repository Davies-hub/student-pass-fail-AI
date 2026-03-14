# src/app.py
"""
Simple Flask app that loads the saved sklearn pipeline and serves a
web form for making pass/fail predictions locally.

Run with:
    .venv\Scripts\python.exe src\app.py
Then open http://127.0.0.1:5000 in your browser.
"""
import os
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# --- Paths and model load -----------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "models", "pipe_lr.joblib")
pipe = joblib.load(MODEL_PATH)

# features used by the model (must match training)
FEATURES = ["attendance_pct", "homework_pct", "midterm_score", "study_hours_per_week"]

# --- Routes -------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    """Render the homepage with the input form."""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts form data (from the HTML form) or JSON (for programmatic access).
    Returns a rendered result page (HTML) if form submitted, or JSON if request was JSON.
    """
    # Accept both JSON and POST form submissions
    if request.is_json:
        data = request.get_json()
        records = data if isinstance(data, list) else [data]
    else:
        # form submission: build a single record using form fields
        form = request.form
        try:
            record = {f: float(form.get(f, 0)) for f in FEATURES}
        except ValueError:
            return "Bad input: numeric values required", 400
        records = [record]

    # Use only Logistic Regression model
    model = pipe

    # Build DataFrame in the same order/columns as training
    X = pd.DataFrame.from_records(records)[FEATURES]

    # Predict
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else [None] * len(preds)

    # If called from form -> render template with results for the single record
    if not request.is_json:
        pred = int(preds[0])
        prob = float(probs[0]) if probs is not None else None
        label = "PASS" if pred == 1 else "FAIL"
        prob_pct = f"{prob * 100:.0f}%" if prob is not None else None
        return render_template(
            "index.html",
            result=True,
            label=label,
            prob=prob_pct,
            values=records[0]
        )

    # If JSON -> return structured JSON
    out = [{"prediction": int(p), "probability": float(q) if q is not None else None} for p, q in zip(preds, probs)]
    return jsonify(out)

if __name__ == "__main__":
    # Run dev server locally
    app.run(host="127.0.0.1", port=5000, debug=True)