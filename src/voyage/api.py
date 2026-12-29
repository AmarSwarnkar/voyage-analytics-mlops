"""Flask service for the trained flight price pipeline."""
import math
import os
from functools import lru_cache

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from voyage.model import FEATURES


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(os.getenv("MODEL_PATH", "artifacts/model.joblib"))


def create_app():
    app = Flask(__name__)

    @app.get("/health")
    def health():
        try:
            get_model()
        except (OSError, ValueError):
            return jsonify(status="unavailable"), 503
        return jsonify(status="ready")

    @app.post("/predict")
    def predict():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != set(FEATURES):
            return jsonify(error="Provide exactly the required flight fields", fields=FEATURES), 400
        for key in FEATURES[:4]:
            if not isinstance(data[key], str) or not data[key].strip():
                return jsonify(error=f"{key} must be a nonempty string"), 400
        for key in FEATURES[4:]:
            if isinstance(data[key], bool) or not isinstance(data[key], (int, float)) or not math.isfinite(data[key]) or data[key] <= 0:
                return jsonify(error=f"{key} must be a positive finite number"), 400
        try:
            model = get_model()
        except (OSError, ValueError):
            return jsonify(error="Model unavailable"), 503
        value = float(model.predict(pd.DataFrame([data], columns=FEATURES))[0])
        return jsonify(predicted_price=round(value, 2))

    return app


app = create_app()
