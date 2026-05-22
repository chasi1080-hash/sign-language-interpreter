"""Flask web server for the ASL Sign Language Interpreter."""

import os

import numpy as np
from flask import Flask, jsonify, render_template, request

from src.sign_classifier import SignClassifier, MODEL_DIR
from src.utils import save_sample, load_dataset, get_dataset_stats

app = Flask(__name__)

MODEL_PATH = os.path.join(MODEL_DIR, "sign_classifier.pkl")
classifier = SignClassifier(model_path=MODEL_PATH)


# ── Pages ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── API ──────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict ASL letter from hand landmarks.

    Expects JSON: {"landmarks": [[x, y, z], ...]}  (21 landmarks)
    Returns JSON: {"letter": "A", "confidence": 0.95}
    """
    data = request.get_json()
    if not data or "landmarks" not in data:
        return jsonify({"error": "Missing landmarks"}), 400

    landmarks = np.array(data["landmarks"])
    if landmarks.shape != (21, 3):
        return jsonify({"error": "Expected 21 landmarks with x, y, z"}), 400

    # Normalise relative to wrist (same as HandDetector.extract_feature_vector)
    wrist = landmarks[0]
    relative = landmarks - wrist
    max_dist = np.max(np.linalg.norm(relative, axis=1))
    if max_dist > 0:
        relative = relative / max_dist
    features = relative.flatten()

    letter, confidence = classifier.predict(features)

    if letter is None:
        return jsonify({"letter": None, "confidence": 0.0})

    return jsonify({"letter": letter, "confidence": round(float(confidence), 3)})


@app.route("/api/collect", methods=["POST"])
def collect():
    """Save a training sample.

    Expects JSON: {"label": "A", "landmarks": [[x, y, z], ...]}
    """
    data = request.get_json()
    if not data or "landmarks" not in data or "label" not in data:
        return jsonify({"error": "Missing label or landmarks"}), 400

    landmarks = np.array(data["landmarks"])
    if landmarks.shape != (21, 3):
        return jsonify({"error": "Expected 21 landmarks"}), 400

    label = data["label"].upper()
    if len(label) != 1 or not label.isalpha():
        return jsonify({"error": "Label must be a single letter A-Z"}), 400

    wrist = landmarks[0]
    relative = landmarks - wrist
    max_dist = np.max(np.linalg.norm(relative, axis=1))
    if max_dist > 0:
        relative = relative / max_dist
    features = relative.flatten()

    save_sample(label, features)
    stats = get_dataset_stats()

    return jsonify({
        "status": "saved",
        "label": label,
        "total_samples": stats.get("total_samples", 0),
    })


@app.route("/api/train", methods=["POST"])
def train():
    """Train the model on collected data."""
    features, labels = load_dataset()

    if len(features) == 0:
        return jsonify({"error": "No training data found"}), 400

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return jsonify({"error": "Need at least 2 different letters"}), 400

    result = classifier.train(features, labels)
    classifier.save()

    return jsonify({
        "accuracy": round(result["accuracy"], 3),
        "report": result["report"],
    })


@app.route("/api/stats", methods=["GET"])
def stats():
    """Get dataset statistics."""
    s = get_dataset_stats()
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({"dataset": s, "model_loaded": model_exists})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
