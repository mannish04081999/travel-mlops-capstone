"""
Flask REST API for the travel ML models.

Endpoints
    GET  /health           -> is the API up and are the models loaded?
    POST /predict          -> flight price prediction (main model)
    POST /predict_gender   -> gender classification from a name

Run locally:
    python api/app.py                       (development server, port 5000)
    gunicorn -b 0.0.0.0:5000 api.app:app    (production server, used in Docker)
"""
import os
import sys

import joblib
import pandas as pd
from flask import Flask, jsonify, request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from src.train_classification import clean_first_name  # noqa: E402  (same cleaning as training)

MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(ROOT, "models"))
PRICE_FEATURES = ["from", "to", "flightType", "agency"]

# Allowed values (from the training data) so we can reject bad input with a clear message
VALID_VALUES = {
    "from": ["Aracaju (SE)", "Brasilia (DF)", "Campo Grande (MS)", "Florianopolis (SC)", "Natal (RN)",
             "Recife (PE)", "Rio de Janeiro (RJ)", "Salvador (BH)", "Sao Paulo (SP)"],
    "flightType": ["economic", "premium", "firstClass"],
    "agency": ["CloudFy", "FlyingDrops", "Rainbow"],
}
VALID_VALUES["to"] = VALID_VALUES["from"]

app = Flask(__name__)


def load_model(file_name):
    """Load a joblib model; return None (instead of crashing) if it is missing."""
    path = os.path.join(MODEL_DIR, file_name)
    try:
        return joblib.load(path)
    except FileNotFoundError:
        app.logger.error("Model file not found: %s", path)
        return None


price_model = load_model("flight_price_model.joblib")
gender_model = load_model("gender_model.joblib")


def validate_flight(record):
    """Return an error message, or None if the record is valid."""
    if not isinstance(record, dict):
        return "Each flight must be a JSON object"
    for field in PRICE_FEATURES:
        if field not in record:
            return f"Missing field: '{field}'"
        if record[field] not in VALID_VALUES[field]:
            return f"Invalid value for '{field}': {record[field]}. Allowed: {VALID_VALUES[field]}"
    if record["from"] == record["to"]:
        return "'from' and 'to' must be different cities"
    return None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok",
                    "price_model_loaded": price_model is not None,
                    "gender_model_loaded": gender_model is not None})


@app.route("/predict", methods=["POST"])
def predict_price():
    """
    Body (one flight or a list of flights):
        {"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}
    """
    if price_model is None:
        return jsonify({"error": "Price model not loaded"}), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be JSON"}), 400

    records = data if isinstance(data, list) else [data]
    for record in records:
        error = validate_flight(record)
        if error:
            return jsonify({"error": error}), 400

    features = pd.DataFrame(records)[PRICE_FEATURES]
    prices = [round(float(p), 2) for p in price_model.predict(features)]
    return jsonify({"predicted_price": prices[0] if len(prices) == 1 else prices})


@app.route("/predict_gender", methods=["POST"])
def predict_gender():
    """Body: {"name": "Maria Silva"}"""
    if gender_model is None:
        return jsonify({"error": "Gender model not loaded"}), 503

    data = request.get_json(silent=True) or {}
    first_name = clean_first_name(data.get("name", ""))
    if not first_name:
        return jsonify({"error": "Field 'name' is required"}), 400

    probabilities = gender_model.predict_proba([first_name])[0]
    best = probabilities.argmax()
    return jsonify({"name": data["name"],
                    "predicted_gender": gender_model.classes_[best],
                    "confidence": round(float(probabilities[best]), 3)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
