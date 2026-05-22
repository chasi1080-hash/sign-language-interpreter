---
name: sign-language-interpreter-dev
description: How to set up, run, generate data, train models, and test the ASL Sign Language Interpreter project.
---

## Setup

```bash
pip install -r requirements.txt
```

No pre-commit hooks are used in this repo.

## Running the App

```bash
python src/main.py
```

Requires a webcam for camera-based features. The app uses Tkinter (included with Python).

## Generating Training Data

Synthetic ASL landmark data:
```bash
python scripts/generate_data.py --n 150   # 150 samples per letter
```

Collecting real data from webcam:
```bash
python scripts/collect_data.py
```

## Training the Model

```bash
python scripts/train_model.py
```

Model is saved to `models/sign_classifier.pkl`.

## Lint / Syntax Check

```bash
python -m pyflakes src/ scripts/
python -m py_compile src/main.py
```

## Key Architecture

- `src/hand_detector.py` — MediaPipe hand landmark detection and feature extraction
- `src/sign_classifier.py` — Random Forest classifier (scikit-learn)
- `src/gui.py` — Tkinter GUI with recognition and data collection modes
- `src/utils.py` — CSV data I/O helpers
- `scripts/generate_data.py` — Synthetic ASL data generator with augmentation
