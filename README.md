# ASL Sign Language Interpreter

A real-time **American Sign Language (ASL)** interpreter that uses your webcam to detect hand gestures and translate them into letters. Built with Python, OpenCV, and MediaPipe.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)

## Features

- **Real-time hand detection** using MediaPipe Hands
- **ASL alphabet recognition** (A–Z) with a trained Random Forest classifier
- **Data collection mode** — capture your own training samples via webcam
- **Model training** — train a custom classifier on your collected data
- **Sentence builder** — combine recognized letters into words and sentences
- **Simple GUI** built with Tkinter (included with Python on Windows)

## Project Structure

```
sign-language-interpreter/
├── src/
│   ├── main.py              # Application entry point
│   ├── gui.py               # Tkinter GUI
│   ├── hand_detector.py     # MediaPipe hand detection
│   ├── sign_classifier.py   # ML classifier (Random Forest)
│   └── utils.py             # Data I/O helpers
├── scripts/
│   ├── collect_data.py      # CLI data collection tool
│   └── train_model.py       # CLI model training tool
├── data/                    # Collected training data (CSV)
├── models/                  # Trained model files
├── requirements.txt
└── README.md
```

---

## Setup on Windows 10

### Step 1 — Install Python

1. Download Python **3.9 or newer** from [python.org/downloads](https://www.python.org/downloads/).
2. **Important:** Check the box **"Add Python to PATH"** during installation.
3. Open **Command Prompt** (press `Win + R`, type `cmd`, press Enter) and verify:
   ```
   python --version
   ```

### Step 2 — Install Git (if you don't have it)

1. Download Git from [git-scm.com/download/win](https://git-scm.com/download/win).
2. Install with the default options.

### Step 3 — Clone the Project

Open **Command Prompt** and run:

```bash
cd %USERPROFILE%\Desktop
git clone https://github.com/chasi1080-hash/sign-language-interpreter.git
cd sign-language-interpreter
```

### Step 4 — Create a Virtual Environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` at the start of your command prompt.

### Step 5 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6 — Run the App

```bash
python src/main.py
```

---

## How to Use

### 1. Collect Training Data

Before the app can recognize signs, you need to train it with your own hand gestures.

**Option A — Using the GUI:**
1. Start the app (`python src/main.py`).
2. Switch to **"Collect Training Data"** mode.
3. Select a letter (e.g., **A**).
4. Hold up the ASL sign for that letter in front of your webcam.
5. Click **"Capture Sample"** — repeat 30–50 times per letter.
6. Change the letter and repeat for each letter you want to recognize.

**Option B — Using the command-line tool:**
```bash
python scripts/collect_data.py
```
- Press **A–Z** to select a letter.
- Press **Space** to capture a sample.
- Press **Q** to quit.

> **Tip:** Collect at least **30 samples per letter** from slightly different angles for better accuracy.

### 2. Train the Model

**Option A — From the GUI:** Click the **"Train Model"** button.

**Option B — From the command line:**
```bash
python scripts/train_model.py
```

### 3. Recognize Signs

1. Switch to **"Recognize Signs"** mode (default).
2. Show an ASL hand sign to the camera.
3. The predicted letter and confidence score will appear on screen.
4. Use the **sentence builder** buttons to form words.

---

## ASL Alphabet Reference

The app recognizes the 26 static ASL finger-spelling letters (A–Z).  
For a visual reference, see: [ASL Alphabet Chart](https://www.lifeprint.com/asl101/fingerspelling/fingerspelling.htm)

> **Note:** Letters **J** and **Z** involve motion and are harder to recognize with a single-frame approach. Start with the static letters for best results.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Cannot open webcam` | Make sure no other app is using your camera. Try restarting. |
| `ModuleNotFoundError` | Make sure you activated the virtual environment (`venv\Scripts\activate`). |
| Low accuracy | Collect more training samples (50+ per letter) and vary your hand position. |
| Slow performance | Close other applications. The app works best at 640×480 resolution. |

---

## Requirements

- Python 3.9+
- Webcam
- Windows 10 (also works on Windows 11, macOS, and Linux)

## License

MIT License — see [LICENSE](LICENSE) for details.
