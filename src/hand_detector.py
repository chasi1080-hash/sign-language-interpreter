"""Hand detection and landmark extraction using MediaPipe."""

import mediapipe as mp
import numpy as np


class HandDetector:
    """Detects hands and extracts landmarks using MediaPipe Hands."""

    def __init__(self, max_hands=2, detection_confidence=0.7, tracking_confidence=0.5):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def detect(self, frame_rgb):
        """Process an RGB frame and return MediaPipe results."""
        return self.hands.process(frame_rgb)

    def extract_landmarks(self, results):
        """Extract normalized landmark coordinates from detection results.

        Returns a list of landmark arrays, one per detected hand.
        Each array has shape (21, 3) with (x, y, z) per landmark.
        """
        if not results.multi_hand_landmarks:
            return []

        all_landmarks = []
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
            )
            all_landmarks.append(landmarks)
        return all_landmarks

    def extract_feature_vector(self, landmarks):
        """Convert raw landmarks into a normalized feature vector for classification.

        Normalizes relative to the wrist (landmark 0) and flattens to 1D.
        """
        wrist = landmarks[0]
        relative = landmarks - wrist

        max_dist = np.max(np.linalg.norm(relative, axis=1))
        if max_dist > 0:
            relative = relative / max_dist

        return relative.flatten()

    def draw_landmarks(self, frame, results):
        """Draw hand landmarks and connections on the frame."""
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )
        return frame

    def get_bounding_box(self, landmarks, frame_shape):
        """Get bounding box coordinates for a hand in pixel space."""
        h, w = frame_shape[:2]
        x_coords = landmarks[:, 0] * w
        y_coords = landmarks[:, 1] * h

        padding = 20
        x_min = max(0, int(np.min(x_coords)) - padding)
        y_min = max(0, int(np.min(y_coords)) - padding)
        x_max = min(w, int(np.max(x_coords)) + padding)
        y_max = min(h, int(np.max(y_coords)) + padding)

        return x_min, y_min, x_max, y_max

    def release(self):
        """Release MediaPipe resources."""
        self.hands.close()
