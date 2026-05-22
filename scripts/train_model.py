"""Standalone script to train the sign language classifier.

Usage:
    python scripts/train_model.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.sign_classifier import SignClassifier
from src.utils import load_dataset, get_dataset_stats


def main():
    print("=== Train ASL Classifier ===\n")

    stats = get_dataset_stats()
    if not stats:
        print("Error: No training data found.")
        print("Run 'python scripts/collect_data.py' first to collect samples.")
        sys.exit(1)

    print(f"Dataset: {stats['total_samples']} samples, {stats['num_classes']} classes")
    print("Samples per class:")
    for label, count in sorted(stats["samples_per_class"].items()):
        print(f"  {label}: {count}")
    print()

    features, labels = load_dataset()

    classifier = SignClassifier()
    result = classifier.train(features, labels)

    print(f"Accuracy: {result['accuracy']:.1%}\n")
    print("Classification Report:")
    print(result["report"])

    classifier.save()
    print("\nDone! You can now run the interpreter with: python src/main.py")


if __name__ == "__main__":
    main()
