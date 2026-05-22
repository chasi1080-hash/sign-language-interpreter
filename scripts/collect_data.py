"""Standalone script to collect training data via the webcam (no GUI required).

Usage:
    python scripts/collect_data.py

Controls:
    - Press a letter key (A-Z) to set the current label.
    - Press SPACE to capture a sample for the current label.
    - Press Q to quit.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2

from src.hand_detector import HandDetector
from src.utils import save_sample, get_dataset_stats


def main():
    detector = HandDetector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        sys.exit(1)

    current_label = "A"
    print("=== ASL Data Collection ===")
    print(f"Current label: {current_label}")
    print("Press A-Z to change label, SPACE to capture, Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = detector.detect(frame_rgb)
        frame = detector.draw_landmarks(frame, results)

        landmarks_list = detector.extract_landmarks(results)
        hand_detected = len(landmarks_list) > 0

        status = "Hand detected" if hand_detected else "No hand"
        cv2.putText(
            frame, f"Label: {current_label}  |  {status}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
        )

        stats = get_dataset_stats()
        if stats:
            count = stats["samples_per_class"].get(current_label, 0)
            cv2.putText(
                frame, f"Samples for '{current_label}': {count}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2,
            )

        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord(" ") and hand_detected:
            features = detector.extract_feature_vector(landmarks_list[0])
            save_sample(current_label, features)
            stats = get_dataset_stats()
            count = stats["samples_per_class"].get(current_label, 0)
            print(f"  Captured sample for '{current_label}' (total: {count})")
        elif 65 <= key <= 90 or 97 <= key <= 122:
            current_label = chr(key).upper()
            print(f"  Label changed to: {current_label}")

    cap.release()
    cv2.destroyAllWindows()
    detector.release()

    stats = get_dataset_stats()
    if stats:
        print(f"\nDataset: {stats['total_samples']} total samples, "
              f"{stats['num_classes']} classes")


if __name__ == "__main__":
    main()
