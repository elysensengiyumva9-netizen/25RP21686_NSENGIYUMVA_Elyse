"""
test_predict.py
---------------------------------
Offline test to verify:
- saved model
- preprocessing pipeline
- label mapping
matches frontend output exactly
"""

import joblib
import json
import pandas as pd
import numpy as np

# ------------------------------
# Paths (same as Flask app)
# ------------------------------
MODEL_PATH = "deployment/best_model.pkl"
CLASS_NAMES_PATH = "deployment/class_names.json"
LABEL_ENCODER_PATH = "deployment/label_encoder.pkl"

# ------------------------------
# Load artifacts
# ------------------------------
model = joblib.load(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_labels_list = json.load(f)

class_labels = {str(i): name for i, name in enumerate(class_labels_list)}

label_encoder = joblib.load(LABEL_ENCODER_PATH)

print("✓ Model, class labels, and encoder loaded")

# ------------------------------
# SAME patient data as frontend
# ------------------------------
patient_data = {
    "age": 34,
    "sex": "Male",
    "cp": "Typical Angina",
    "trestbps": 111,
    "chol": 122.4,
    "fbs": False,
    "restecg": "Normal",
    "thalach": 133.7,
    "exang": "Yes",
    "oldpeak": 1.0,
    "slope": "Upsloping",
    "ca": 2,
    "thal": "Normal"
}

df = pd.DataFrame([patient_data])

print("\nInput DataFrame:")
print(df)

# ------------------------------
# Predict
# ------------------------------
prediction = model.predict(df)[0]
probabilities = model.predict_proba(df)[0]

pred_int = int(prediction)
pred_class_name = class_labels[str(pred_int)]
confidence = probabilities[pred_int] * 100

print("\nPrediction Result")
print("-" * 40)
print(f"Predicted Class Index : {pred_int}")
print(f"Predicted Class Name  : {pred_class_name}")
print(f"Confidence            : {confidence:.2f}%")

# ------------------------------
# Full probability breakdown
# ------------------------------
print("\nProbability Breakdown")
print("-" * 40)

for i, p in enumerate(probabilities):
    name = class_labels[str(i)]
    print(f"{name:20s}: {p*100:.2f}%")
