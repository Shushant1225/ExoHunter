from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model_pipeline.joblib"
FRONTEND_DIR = ROOT / "frontend"
FEATURES = [
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration", "koi_depth",
    "koi_prad", "koi_teq", "koi_insol", "koi_model_snr",
    "koi_steff", "koi_slogg", "koi_srad"
]

app = Flask(__name__, static_folder=str(FRONTEND_DIR))
CORS(app)
model = None
model_error = None
shap_background = None
shap_explainer = None

def load_model():
    global model, model_error, shap_background, shap_explainer
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run the notebook first to create models/model_pipeline.joblib."
            )
        model = joblib.load(MODEL_PATH)
        background_path = ROOT / "models" / "shap_background.csv"
        if background_path.exists():
            shap_background = pd.read_csv(background_path)
            expected = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else list(shap_background.columns)
            shap_background = shap_background.reindex(columns=expected)
        model_error = None
    except Exception as exc:
        model = None
        model_error = str(exc)

load_model()

@app.get("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.get("/health")
def health():
    return jsonify({
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "message": model_error
    }), (200 if model is not None else 503)

@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model is not loaded. Train/export it from the notebook first.", "details": model_error}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object containing the feature values."}), 400

    values = {}
    missing = []
    for feature in FEATURES:
        value = payload.get(feature, None)
        if value in (None, ""):
            missing.append(feature)
            values[feature] = np.nan
        else:
            try:
                values[feature] = float(value)
            except (TypeError, ValueError):
                return jsonify({"error": f"'{feature}' must be numeric."}), 400

    # A small number of fields may be blank because the pipeline imputes missing values.
    if len(missing) > len(FEATURES) - 5:
        return jsonify({"error": "Please provide at least five numeric measurements.", "missing_fields": missing}), 400

    # Recreate the same simple derived features used in the training notebook.
    period, duration = values.get("koi_period"), values.get("koi_duration")
    radius, depth = values.get("koi_prad"), values.get("koi_depth")
    values["duration_period_ratio"] = (duration / period) if pd.notna(duration) and pd.notna(period) and period != 0 else np.nan
    values["log_planet_radius"] = np.log1p(max(radius, 0)) if pd.notna(radius) else np.nan
    values["log_transit_depth"] = np.log1p(max(depth, 0)) if pd.notna(depth) else np.nan
    row = pd.DataFrame([values])
    # Match the exact feature order selected by the training notebook.
    expected = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else None
    if expected:
        row = row.reindex(columns=expected)
    try:
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        positive_index = list(model.classes_).index(1)
        probability = float(probabilities[positive_index])
        # Instance-level SHAP values are generated when SHAP and the saved background sample are available.
        explanation = []
        global shap_explainer
        if shap_background is not None:
            try:
                import shap
                if shap_explainer is None:
                    shap_explainer = shap.Explainer(model.predict_proba, shap_background)
                shap_result = shap_explainer(row)
                shap_values = shap_result.values
                if getattr(shap_values, "ndim", 0) == 3:
                    contributions = shap_values[0, :, positive_index]
                elif getattr(shap_values, "ndim", 0) == 2:
                    contributions = shap_values[0]
                else:
                    contributions = np.asarray(shap_values).reshape(-1)
                explanation = [
                    {"feature": str(name), "contribution": round(float(value), 5)}
                    for name, value in sorted(zip(row.columns, contributions), key=lambda item: abs(item[1]), reverse=True)[:5]
                ]
            except Exception:
                explanation = []
        label = "CONFIRMED-PLANET-LIKE" if prediction == 1 else "FALSE-POSITIVE-LIKE"
        return jsonify({
            "prediction": label,
            "predicted_class": prediction,
            "probability_confirmed_like": round(probability, 4),
            "probability_false_positive_like": round(1 - probability, 4),
            "shap_explanation": explanation,
            "explanation_note": "SHAP contributions are relative to the saved background sample; an empty list means SHAP was unavailable for this prediction.",
            "note": "Model estimate only; not an astronomical confirmation."
        })
    except Exception as exc:
        return jsonify({"error": "Prediction failed.", "details": str(exc)}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
