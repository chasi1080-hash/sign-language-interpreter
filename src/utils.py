"""Utility functions for the sign language interpreter."""

import os
import csv

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def save_sample(label, feature_vector, filepath=None):
    """Append a single training sample (label + features) to a CSV file."""
    if filepath is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        filepath = os.path.join(DATA_DIR, "training_data.csv")

    row = [label] + feature_vector.tolist()
    file_exists = os.path.exists(filepath)

    with open(filepath, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["label"] + [f"f{i}" for i in range(len(feature_vector))]
            writer.writerow(header)
        writer.writerow(row)


def load_dataset(filepath=None):
    """Load the training dataset from CSV.

    Returns:
        Tuple of (features, labels) as numpy arrays.
    """
    if filepath is None:
        filepath = os.path.join(DATA_DIR, "training_data.csv")

    if not os.path.exists(filepath):
        return np.array([]), np.array([])

    features = []
    labels = []

    with open(filepath, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            labels.append(row[0])
            features.append([float(x) for x in row[1:]])

    return np.array(features), np.array(labels)


def get_dataset_stats(filepath=None):
    """Get statistics about the collected dataset."""
    if filepath is None:
        filepath = os.path.join(DATA_DIR, "training_data.csv")

    if not os.path.exists(filepath):
        return {}

    features, labels = load_dataset(filepath)
    if len(labels) == 0:
        return {}

    unique, counts = np.unique(labels, return_counts=True)
    return {
        "total_samples": len(labels),
        "num_classes": len(unique),
        "samples_per_class": dict(zip(unique.tolist(), counts.tolist())),
    }
