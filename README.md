# ASL Sign Language Interpreter

A real-time **American Sign Language (ASL)** interpreter that uses your webcam to detect hand gestures and translate them into letters. Built with Python, OpenCV, and MediaPipe.

**Works out of the box** — includes a pre-trained model (95% accuracy) with 3,900 training samples.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)

## Features

- **Real-time hand detection** using MediaPipe Hands
- **ASL alphabet recognition** (A–Z) with a pre-trained Random Forest classifier (95% accuracy)
- **Pre-trained model included** — works immediately after install, no data collection needed
- **Data collection mode** — capture your own training samples to improve accuracy
- **Model training** — retrain the classifier on your own data
- **Sentence builder** — combine recognized letters into words and sentences
- **Modern web interface** — browser-based UI with real-time webcam feed
- **Desktop GUI** also available (Tkinter, included with Python on Windows)

## Project Structure

```
sign-language-interpreter/
├── app.py                   # Flask web server (web frontend)
├── templates/
│   └── index.html           # Web UI page
├── static/
│   ├── css/style.css        # Web UI styles
│   └── js/app.js            # Web UI logic + MediaPipe integration
├── src/
│   ├── main.py              # Desktop GUI entry point
│   ├── gui.py               # Tkinter desktop GUI
│   ├── hand_detector.py     # MediaPipe hand detection (Python)
│   ├── sign_classifier.py   # ML classifier (Random Forest)
│   └── utils.py             # Data I/O helpers
├── scripts/
│   ├── generate_data.py     # Synthetic ASL data generator
│   ├── collect_data.py      # CLI data collection tool (webcam)
│   └── train_model.py       # CLI model training tool
├── data/
│   └── training_data.csv    # 3,900 pre-generated training samples
├── models/
│   └── sign_classifier.pkl  # Pre-trained model (95% accuracy)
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

### Step 3 — Clone the Project to Your Desktop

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

**Option A — Web App (recommended):**
```bash
python app.py
```
Open your browser and go to **http://localhost:5000**

**Option B — Desktop GUI:**
```bash
python src/main.py
```

Both options **start recognizing ASL signs immediately** using the pre-trained model.

---

## How to Use

### Quick Start (Recognition Mode)

The app comes with a **pre-trained model** — just install and run:

1. Start the web app (`python app.py`) and open **http://localhost:5000** in your browser.
2. Click **"Start Camera"** and allow webcam access.
3. Show an ASL hand sign to your webcam.
4. The predicted letter and confidence score appear on screen.
5. Use the **sentence builder** buttons to form words.

### Improve Accuracy with Your Own Data

The pre-trained model uses synthetic hand landmark data. You can improve accuracy by collecting real samples from your webcam:

**Option A — Using the GUI:**
1. Switch to **"Collect Training Data"** mode.
2. Select a letter (e.g., **A**).
3. Hold up the ASL sign for that letter in front of your webcam.
4. Click **"Capture Sample"** — repeat 30–50 times per letter.
5. Change the letter and repeat for each letter you want to improve.
6. Click **"Train Model"** to retrain with your data.

**Option B — Using the command-line tool:**
```bash
python scripts/collect_data.py
```
- Press **A–Z** to select a letter.
- Press **Space** to capture a sample.
- Press **Q** to quit.
- Then train: `python scripts/train_model.py`

### Regenerate Synthetic Data

To regenerate the synthetic training data (e.g., with more samples):
```bash
python scripts/generate_data.py --n 200
python scripts/train_model.py
```

---

## Pre-Trained Model Details

| Metric | Value |
|--------|-------|
| Algorithm | Random Forest (200 trees) |
| Training samples | 3,900 (150 per letter × 26 letters) |
| Test accuracy | **95.3%** |
| Input features | 63 (21 landmarks × 3 coordinates, normalised) |
| Letters supported | A–Z (26 classes) |

The model was trained on synthetic hand landmark data generated from realistic ASL finger configurations with augmentation (noise, rotation, scaling).

---

## ASL Alphabet Reference

The app recognizes the 26 ASL finger-spelling letters (A–Z).
For a visual reference, see: [ASL Alphabet Chart](https://www.lifeprint.com/asl101/fingerspelling/fingerspelling.htm)

> **Note:** Letters **J** and **Z** involve motion and are harder to recognize with a single-frame approach. Start with the static letters for best results.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Cannot open webcam` | Make sure no other app is using your camera. Try restarting. |
| `ModuleNotFoundError` | Make sure you activated the virtual environment (`venv\Scripts\activate`). |
| Low accuracy | Collect your own training samples (50+ per letter) and retrain. |
| Slow performance | Close other applications. The app works best at 640×480 resolution. |
| `pip install` fails | Try `python -m pip install -r requirements.txt` or update pip: `python -m pip install --upgrade pip`. |

---

## Requirements

- Python 3.9+
- Webcam
- Windows 10 (also works on Windows 11, macOS, and Linux)

## License

MIT License — see [LICENSE](LICENSE) for details.
