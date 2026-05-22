"""Generate synthetic ASL hand landmark training data.

Each ASL letter is defined by a base hand configuration (21 MediaPipe landmarks)
that reflects the real finger positions for that sign.  Gaussian noise and small
random rotations are added to create natural variation.

Usage:
    python scripts/generate_data.py          # 150 samples per letter (default)
    python scripts/generate_data.py --n 200  # 200 samples per letter
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np

from src.utils import save_sample

# ── MediaPipe hand landmark indices ──────────────────────────────────
# 0  WRIST
# 1  THUMB_CMC       5  INDEX_MCP       9  MIDDLE_MCP     13 RING_MCP      17 PINKY_MCP
# 2  THUMB_MCP       6  INDEX_PIP      10  MIDDLE_PIP     14 RING_PIP      18 PINKY_PIP
# 3  THUMB_IP        7  INDEX_DIP      11  MIDDLE_DIP     15 RING_DIP      19 PINKY_DIP
# 4  THUMB_TIP       8  INDEX_TIP      12  MIDDLE_TIP     16 RING_TIP      20 PINKY_TIP

# Helper: build a 21×3 landmark array from a compact description.
# Positions are in a normalised coordinate system (roughly 0–1) where
# x increases to the right, y increases downward, and z is depth (small).

def _fist_base():
    """Closed fist — all fingers curled into the palm."""
    return np.array([
        [0.50, 0.80, 0.00],  # 0  WRIST
        [0.62, 0.72, 0.00],  # 1  THUMB_CMC
        [0.70, 0.62, 0.00],  # 2  THUMB_MCP
        [0.72, 0.55, 0.00],  # 3  THUMB_IP
        [0.68, 0.50, 0.00],  # 4  THUMB_TIP
        [0.58, 0.48, 0.00],  # 5  INDEX_MCP
        [0.56, 0.42, -0.04], # 6  INDEX_PIP
        [0.54, 0.48, -0.06], # 7  INDEX_DIP
        [0.53, 0.54, -0.05], # 8  INDEX_TIP
        [0.48, 0.46, 0.00],  # 9  MIDDLE_MCP
        [0.46, 0.40, -0.04], # 10 MIDDLE_PIP
        [0.45, 0.46, -0.06], # 11 MIDDLE_DIP
        [0.44, 0.52, -0.05], # 12 MIDDLE_TIP
        [0.40, 0.48, 0.00],  # 13 RING_MCP
        [0.38, 0.42, -0.04], # 14 RING_PIP
        [0.37, 0.48, -0.06], # 15 RING_DIP
        [0.36, 0.54, -0.05], # 16 RING_TIP
        [0.33, 0.52, 0.00],  # 17 PINKY_MCP
        [0.32, 0.48, -0.03], # 18 PINKY_PIP
        [0.31, 0.53, -0.05], # 19 PINKY_DIP
        [0.30, 0.58, -0.04], # 20 PINKY_TIP
    ])


def _open_hand():
    """Fully open hand — all fingers extended."""
    return np.array([
        [0.50, 0.85, 0.00],  # 0  WRIST
        [0.65, 0.75, 0.00],  # 1  THUMB_CMC
        [0.74, 0.65, 0.00],  # 2  THUMB_MCP
        [0.80, 0.55, 0.00],  # 3  THUMB_IP
        [0.85, 0.47, 0.00],  # 4  THUMB_TIP
        [0.58, 0.50, 0.00],  # 5  INDEX_MCP
        [0.60, 0.35, 0.00],  # 6  INDEX_PIP
        [0.61, 0.23, 0.00],  # 7  INDEX_DIP
        [0.62, 0.14, 0.00],  # 8  INDEX_TIP
        [0.48, 0.48, 0.00],  # 9  MIDDLE_MCP
        [0.48, 0.32, 0.00],  # 10 MIDDLE_PIP
        [0.48, 0.20, 0.00],  # 11 MIDDLE_DIP
        [0.48, 0.11, 0.00],  # 12 MIDDLE_TIP
        [0.39, 0.50, 0.00],  # 13 RING_MCP
        [0.37, 0.34, 0.00],  # 14 RING_PIP
        [0.36, 0.22, 0.00],  # 15 RING_DIP
        [0.35, 0.13, 0.00],  # 16 RING_TIP
        [0.30, 0.54, 0.00],  # 17 PINKY_MCP
        [0.27, 0.40, 0.00],  # 18 PINKY_PIP
        [0.25, 0.30, 0.00],  # 19 PINKY_DIP
        [0.23, 0.22, 0.00],  # 20 PINKY_TIP
    ])


def _extend_finger(base, finger, tip_y=0.14):
    """Extend a single finger from a fist base. finger: 'index', 'middle', 'ring', 'pinky'."""
    lm = base.copy()
    offsets = {
        "index":  (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring":   (13, 14, 15, 16),
        "pinky":  (17, 18, 19, 20),
    }
    ref = _open_hand()
    for idx in offsets[finger]:
        lm[idx] = ref[idx].copy()
    return lm


def _curl_finger(base, finger):
    """Curl a single finger from an open hand."""
    lm = base.copy()
    ref = _fist_base()
    offsets = {
        "index":  (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring":   (13, 14, 15, 16),
        "pinky":  (17, 18, 19, 20),
    }
    for idx in offsets[finger]:
        lm[idx] = ref[idx].copy()
    return lm


# ── ASL letter configurations ───────────────────────────────────────

def _letter_A():
    """A: Fist with thumb alongside (thumb up beside index)."""
    lm = _fist_base()
    lm[4] = [0.62, 0.42, 0.01]  # thumb tip beside index
    return lm


def _letter_B():
    """B: Open hand, fingers together, thumb tucked across palm."""
    lm = _open_hand()
    lm[3] = [0.55, 0.60, -0.03]  # thumb IP across palm
    lm[4] = [0.48, 0.58, -0.04]  # thumb tip tucked
    return lm


def _letter_C():
    """C: Curved open hand forming a C shape."""
    lm = _open_hand()
    # curve all fingers inward
    for i in [8, 12, 16, 20]:
        lm[i][0] += 0.06
        lm[i][1] += 0.08
    for i in [7, 11, 15, 19]:
        lm[i][0] += 0.04
        lm[i][1] += 0.05
    lm[4] = [0.78, 0.52, 0.00]  # thumb slightly curved
    return lm


def _letter_D():
    """D: Index finger up, other fingers curled, thumb touches middle finger."""
    lm = _fist_base()
    # extend index
    ref = _open_hand()
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    lm[4] = [0.52, 0.44, -0.03]  # thumb touching middle finger
    return lm


def _letter_E():
    """E: All fingers curled down, thumb tucked under fingers."""
    lm = _fist_base()
    lm[4] = [0.55, 0.55, -0.04]  # thumb tucked under
    # fingers slightly more curled
    for i in [8, 12, 16, 20]:
        lm[i][1] += 0.02
    return lm


def _letter_F():
    """F: Index and thumb form circle, other fingers extended."""
    lm = _open_hand()
    # curl index to touch thumb
    lm[7] = [0.66, 0.38, -0.03]
    lm[8] = [0.70, 0.45, -0.04]  # index tip near thumb
    lm[4] = [0.72, 0.48, -0.03]  # thumb tip touching index
    return lm


def _letter_G():
    """G: Index pointing sideways, thumb pointing sideways."""
    lm = _fist_base()
    # index extended sideways
    lm[6] = [0.65, 0.46, 0.00]
    lm[7] = [0.73, 0.44, 0.00]
    lm[8] = [0.80, 0.43, 0.00]
    # thumb extended sideways
    lm[3] = [0.72, 0.58, 0.01]
    lm[4] = [0.78, 0.56, 0.01]
    return lm


def _letter_H():
    """H: Index and middle extended sideways together."""
    lm = _fist_base()
    # index sideways
    lm[6] = [0.65, 0.45, 0.00]
    lm[7] = [0.73, 0.43, 0.00]
    lm[8] = [0.80, 0.42, 0.00]
    # middle sideways
    lm[10] = [0.63, 0.42, 0.00]
    lm[11] = [0.70, 0.39, 0.00]
    lm[12] = [0.77, 0.37, 0.00]
    return lm


def _letter_I():
    """I: Fist with pinky extended up."""
    lm = _fist_base()
    ref = _open_hand()
    for i in (17, 18, 19, 20):
        lm[i] = ref[i].copy()
    lm[4] = [0.60, 0.50, -0.02]  # thumb tucked
    return lm


def _letter_J():
    """J: Like I but pinky traces J motion — static: pinky extended and angled."""
    lm = _letter_I()
    # angle pinky slightly outward
    lm[20][0] -= 0.05
    lm[20][1] += 0.05
    lm[19][0] -= 0.03
    return lm


def _letter_K():
    """K: Index up, middle angled, thumb between them."""
    lm = _fist_base()
    ref = _open_hand()
    # index extended up
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    # middle extended at angle
    lm[10] = [0.50, 0.36, 0.00]
    lm[11] = [0.52, 0.28, 0.00]
    lm[12] = [0.54, 0.22, 0.00]
    # thumb between index and middle
    lm[3] = [0.58, 0.42, 0.01]
    lm[4] = [0.54, 0.38, 0.01]
    return lm


def _letter_L():
    """L: Index up, thumb extended sideways forming L."""
    lm = _fist_base()
    ref = _open_hand()
    # index up
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    # thumb extended sideways
    lm[2] = [0.72, 0.65, 0.00]
    lm[3] = [0.80, 0.58, 0.00]
    lm[4] = [0.86, 0.52, 0.00]
    return lm


def _letter_M():
    """M: Fist with thumb under three fingers."""
    lm = _fist_base()
    lm[4] = [0.40, 0.56, -0.05]  # thumb under ring/pinky
    # three fingers drape over thumb
    lm[8] = [0.56, 0.58, -0.04]
    lm[12] = [0.48, 0.58, -0.04]
    lm[16] = [0.40, 0.58, -0.04]
    return lm


def _letter_N():
    """N: Fist with thumb under two fingers."""
    lm = _fist_base()
    lm[4] = [0.44, 0.56, -0.05]  # thumb under middle/ring
    lm[8] = [0.56, 0.56, -0.04]
    lm[12] = [0.48, 0.56, -0.04]
    return lm


def _letter_O():
    """O: All fingertips touch thumb forming O shape."""
    lm = _fist_base()
    center_x, center_y = 0.55, 0.42
    lm[4] = [center_x + 0.06, center_y + 0.02, -0.02]
    lm[8] = [center_x + 0.04, center_y - 0.02, -0.02]
    lm[12] = [center_x, center_y - 0.03, -0.02]
    lm[16] = [center_x - 0.04, center_y - 0.01, -0.02]
    lm[20] = [center_x - 0.06, center_y + 0.02, -0.02]
    # adjust PIPs for rounder shape
    lm[6] = [0.60, 0.36, -0.01]
    lm[10] = [0.52, 0.34, -0.01]
    lm[14] = [0.44, 0.36, -0.01]
    lm[18] = [0.38, 0.40, -0.01]
    return lm


def _letter_P():
    """P: Like K but pointing downward."""
    lm = _letter_K()
    # rotate hand so fingers point down
    center = lm[0].copy()
    for i in range(21):
        lm[i][1] = center[1] - (lm[i][1] - center[1]) * 0.5 + 0.1
    lm[8][1] = 0.92
    lm[12][1] = 0.88
    return lm


def _letter_Q():
    """Q: Like G but pointing downward."""
    lm = _letter_G()
    # rotate down
    lm[8] = [0.75, 0.90, 0.00]
    lm[7] = [0.70, 0.82, 0.00]
    lm[4] = [0.72, 0.85, 0.01]
    return lm


def _letter_R():
    """R: Index and middle crossed and extended."""
    lm = _fist_base()
    ref = _open_hand()
    # index extended
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    # middle extended and crossed over index
    lm[10] = [0.52, 0.34, 0.01]
    lm[11] = [0.55, 0.24, 0.02]
    lm[12] = [0.58, 0.16, 0.02]
    return lm


def _letter_S():
    """S: Fist with thumb over fingers."""
    lm = _fist_base()
    lm[4] = [0.54, 0.48, 0.03]  # thumb across front of fingers
    lm[3] = [0.60, 0.50, 0.02]
    return lm


def _letter_T():
    """T: Fist with thumb between index and middle."""
    lm = _fist_base()
    lm[4] = [0.54, 0.48, 0.03]  # thumb between index and middle
    lm[3] = [0.58, 0.50, 0.02]
    return lm


def _letter_U():
    """U: Index and middle extended up, together."""
    lm = _fist_base()
    ref = _open_hand()
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    for i in (9, 10, 11, 12):
        lm[i] = ref[i].copy()
    lm[4] = [0.58, 0.52, -0.02]
    return lm


def _letter_V():
    """V: Index and middle extended up, spread apart."""
    lm = _fist_base()
    ref = _open_hand()
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    for i in (9, 10, 11, 12):
        lm[i] = ref[i].copy()
    # spread index and middle apart
    lm[8][0] += 0.05
    lm[7][0] += 0.03
    lm[12][0] -= 0.05
    lm[11][0] -= 0.03
    return lm


def _letter_W():
    """W: Index, middle, and ring extended up, spread."""
    lm = _fist_base()
    ref = _open_hand()
    for i in (5, 6, 7, 8):
        lm[i] = ref[i].copy()
    for i in (9, 10, 11, 12):
        lm[i] = ref[i].copy()
    for i in (13, 14, 15, 16):
        lm[i] = ref[i].copy()
    # spread fingers
    lm[8][0] += 0.05
    lm[16][0] -= 0.05
    lm[4] = [0.55, 0.56, -0.03]  # thumb tucked
    return lm


def _letter_X():
    """X: Index finger bent into hook, rest curled."""
    lm = _fist_base()
    # index extended but tip bent
    lm[6] = [0.58, 0.36, 0.00]
    lm[7] = [0.62, 0.30, -0.02]
    lm[8] = [0.60, 0.36, -0.04]  # hooked back
    return lm


def _letter_Y():
    """Y: Thumb and pinky extended, other fingers curled."""
    lm = _fist_base()
    ref = _open_hand()
    # extend thumb
    lm[2] = ref[2].copy()
    lm[3] = ref[3].copy()
    lm[4] = ref[4].copy()
    # extend pinky
    for i in (17, 18, 19, 20):
        lm[i] = ref[i].copy()
    return lm


def _letter_Z():
    """Z: Index traces Z motion — static: index extended diagonally."""
    lm = _fist_base()
    lm[6] = [0.62, 0.40, 0.00]
    lm[7] = [0.68, 0.32, 0.00]
    lm[8] = [0.72, 0.26, 0.00]
    # angled slightly
    lm[8][0] -= 0.04
    return lm


ASL_CONFIGS = {
    "A": _letter_A, "B": _letter_B, "C": _letter_C, "D": _letter_D,
    "E": _letter_E, "F": _letter_F, "G": _letter_G, "H": _letter_H,
    "I": _letter_I, "J": _letter_J, "K": _letter_K, "L": _letter_L,
    "M": _letter_M, "N": _letter_N, "O": _letter_O, "P": _letter_P,
    "Q": _letter_Q, "R": _letter_R, "S": _letter_S, "T": _letter_T,
    "U": _letter_U, "V": _letter_V, "W": _letter_W, "X": _letter_X,
    "Y": _letter_Y, "Z": _letter_Z,
}


# ── Data augmentation ────────────────────────────────────────────────

def _normalise(landmarks):
    """Normalise landmarks relative to wrist (same as HandDetector)."""
    wrist = landmarks[0]
    relative = landmarks - wrist
    max_dist = np.max(np.linalg.norm(relative, axis=1))
    if max_dist > 0:
        relative = relative / max_dist
    return relative.flatten()


def _augment(landmarks, rng, noise_std=0.012):
    """Apply random noise, scale, and rotation to landmarks."""
    lm = landmarks.copy()

    # Add Gaussian noise
    lm += rng.normal(0, noise_std, lm.shape)

    # Random scale (±10 %)
    scale = rng.uniform(0.90, 1.10)
    center = lm[0].copy()
    lm = center + (lm - center) * scale

    # Random rotation around z-axis (±15°)
    angle = rng.uniform(-0.26, 0.26)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    for i in range(len(lm)):
        x, y = lm[i, 0] - center[0], lm[i, 1] - center[1]
        lm[i, 0] = center[0] + x * cos_a - y * sin_a
        lm[i, 1] = center[1] + x * sin_a + y * cos_a

    # Random translation (±5 %)
    lm[:, 0] += rng.uniform(-0.05, 0.05)
    lm[:, 1] += rng.uniform(-0.05, 0.05)

    return lm


# ── Main ─────────────────────────────────────────────────────────────

def generate(samples_per_letter=150, seed=42):
    """Generate synthetic training data for all ASL letters."""
    rng = np.random.default_rng(seed)

    total = 0
    for letter, config_fn in sorted(ASL_CONFIGS.items()):
        base = config_fn()
        for _ in range(samples_per_letter):
            augmented = _augment(base, rng)
            features = _normalise(augmented)
            save_sample(letter, features)
        total += samples_per_letter
        print(f"  {letter}: {samples_per_letter} samples generated")

    print(f"\nTotal: {total} samples for {len(ASL_CONFIGS)} letters")
    return total


def main():
    parser = argparse.ArgumentParser(description="Generate ASL training data")
    parser.add_argument(
        "--n", type=int, default=150,
        help="Number of samples per letter (default: 150)",
    )
    args = parser.parse_args()

    # Remove old data file so we start fresh
    data_file = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "training_data.csv"
    )
    if os.path.exists(data_file):
        os.remove(data_file)
        print("Removed old training data.\n")

    print(f"Generating {args.n} samples per letter …\n")
    generate(samples_per_letter=args.n)
    print("\nDone! Run 'python scripts/train_model.py' next to train the model.")


if __name__ == "__main__":
    main()
