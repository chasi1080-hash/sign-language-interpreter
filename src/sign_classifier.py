"""Sign language gesture classifier using scikit-learn."""

import os
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class SignClassifier:
    """Classifies hand landmark feature vectors into ASL letters."""

    def __init__(self, model_path=None):
        self.model = None
        self.labels = LABELS

        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def train(self, features, labels, test_size=0.2):
        """Train the classifier on collected feature vectors and labels.

        Args:
            features: numpy array of shape (n_samples, 63) — flattened landmarks.
            labels: numpy array of shape (n_samples,) — letter labels.
            test_size: fraction of data to hold out for testing.

        Returns:
            Dictionary with training results (accuracy, report).
        """
        x_train, x_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=42, stratify=labels
        )

        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(x_train, y_train)

        predictions = self.model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions)

        return {"accuracy": accuracy, "report": report}

    def predict(self, feature_vector):
        """Predict the sign language letter for a feature vector.

        Args:
            feature_vector: numpy array of shape (63,).

        Returns:
            Tuple of (predicted_label, confidence).
        """
        if self.model is None:
            return None, 0.0

        feature_vector = feature_vector.reshape(1, -1)
        prediction = self.model.predict(feature_vector)[0]
        probabilities = self.model.predict_proba(feature_vector)[0]
        confidence = np.max(probabilities)

        return prediction, confidence

    def save(self, path=None):
        """Save the trained model to disk."""
        if path is None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            path = os.path.join(MODEL_DIR, "sign_classifier.pkl")

        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "labels": self.labels}, f)
        print(f"Model saved to {path}")

    def load(self, path):
        """Load a trained model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.labels = data["labels"]
        print(f"Model loaded from {path}")
