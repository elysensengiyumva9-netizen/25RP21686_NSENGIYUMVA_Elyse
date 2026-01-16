"""
Heart Disease Risk Prediction System
Flask REST API – Fully Aligned With Training Pipeline
"""

from flask import Flask, request, jsonify, render_template
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime
import os

# -----------------------------------------------------------------------------
# App setup
# -----------------------------------------------------------------------------
app = Flask(__name__)

# -----------------------------------------------------------------------------
# Paths to deployment artifacts (MATCH NOTEBOOK OUTPUT)
# -----------------------------------------------------------------------------
MODEL_PATH = "deployment/best_model.pkl"
CLASS_NAMES_PATH = "deployment/class_names.json"

# -----------------------------------------------------------------------------
# Globals
# -----------------------------------------------------------------------------
model = None
class_labels = None

# -----------------------------------------------------------------------------
# Load trained artifacts
# -----------------------------------------------------------------------------
def load_model_deployment():
    global model, class_labels

    if not os.path.exists(MODEL_PATH):
        print(" Model file not found:", MODEL_PATH)
        return False

    if not os.path.exists(CLASS_NAMES_PATH):
        print(" Class names file not found:", CLASS_NAMES_PATH)
        return False

    model = joblib.load(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r") as f:
        labels = json.load(f)
        class_labels = {str(i): lbl for i, lbl in enumerate(labels)}

    print("✓ Model and class labels loaded successfully")
    return True


print("=" * 80)
print("LOADING HEART DISEASE PREDICTION MODEL")
print("=" * 80)
if not load_model_deployment():
    print(" Deployment artifacts missing")
else:
    print(" MODEL READY")
print("=" * 80)

# -----------------------------------------------------------------------------
# Input schema (MUST MATCH TRAINING)
# -----------------------------------------------------------------------------
REQUIRED_COLUMNS = [
    "age", "trestbps", "chol", "thalach", "oldpeak", "ca",
    "sex", "cp", "fbs", "restecg", "exang", "slope", "thal"
]

NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

# -----------------------------------------------------------------------------
# Input normalization (CRITICAL)
# -----------------------------------------------------------------------------
def normalize_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw JSON / form input into model-ready DataFrame
    """

    # Ensure all columns exist
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    # Enforce column order
    df = df[REQUIRED_COLUMNS]

    # Numeric conversion
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # sex mapping (allow Male/Female or numeric)
    df["sex"] = df["sex"].map({
        "Male": 1, "male": 1, "M": 1,
        "Female": 0, "female": 0, "F": 0
    }).fillna(df["sex"])

    # fbs mapping
    df["fbs"] = df["fbs"].apply(
        lambda x: 1 if str(x).lower() in ["1", "true", "yes"] else 0
    )

    # Clean categorical text
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip()

    return df

# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index_25RP21686.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy" if model else "unavailable",
        "model_loaded": model is not None,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })


@app.route("/api/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_loaded": model is not None,
        "classes": class_labels,
        "num_classes": len(class_labels)
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        if model is None:
            return jsonify({"success": False, "error": "Model not loaded"}), 500

        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "No input data"}), 400

        input_df = normalize_input_dataframe(pd.DataFrame([data]))

        # Pipeline handles preprocessing
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        pred_int = int(prediction)
        confidence = float(probabilities[pred_int]) * 100

        risk_levels = {
            0: ("No Risk", "#28a745", "Maintain healthy lifestyle"),
            1: ("Very Mild Risk", "#90ee90", "Regular monitoring advised"),
            2: ("Mild Risk", "#ffc107", "Consult cardiologist"),
            3: ("Severe Risk", "#fd7e14", "Immediate medical attention"),
            4: ("Critical", "#dc3545", "Emergency care required"),
        }

        level, color, recommendation = risk_levels.get(
            pred_int, ("Unknown", "#6c757d", "Consult doctor")
        )

        return jsonify({
            "success": True,
            "prediction": {
                "class": pred_int,
                "class_name": class_labels.get(str(pred_int)),
                "confidence": round(confidence, 2),
                "risk_level": level,
                "color": color,
                "recommendation": recommendation
            },
            "probabilities": [
                {
                    "class": i,
                    "class_name": class_labels.get(str(i)),
                    "probability": float(p) * 100
                }
                for i, p in enumerate(probabilities)
            ],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": "Prediction failed",
            "message": str(e)
        }), 500


@app.route("/api/batch_predict", methods=["POST"])
def batch_predict():
    try:
        data = request.get_json()
        patients = data.get("patients")

        input_df = normalize_input_dataframe(pd.DataFrame(patients))
        preds = model.predict(input_df)
        probs = model.predict_proba(input_df)

        results = []
        for i, (p, pr) in enumerate(zip(preds, probs)):
            results.append({
                "patient_index": i,
                "prediction": int(p),
                "class_name": class_labels.get(str(int(p))),
                "confidence": float(pr[int(p)]) * 100
            })

        return jsonify({
            "success": True,
            "results": results
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("\nAvailable Endpoints:")
    print(" GET  /")
    print(" GET  /api/info")
    print(" GET  /api/health")
    print(" POST /api/predict")
    print(" POST /api/batch_predict\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
