"""Tkinter-based GUI for the sign language interpreter."""

import os
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.hand_detector import HandDetector
from src.sign_classifier import SignClassifier, MODEL_DIR
from src.utils import save_sample, load_dataset, get_dataset_stats

MODEL_PATH = os.path.join(MODEL_DIR, "sign_classifier.pkl")


class SignLanguageApp:
    """Main GUI application for real-time ASL interpretation."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ASL Sign Language Interpreter")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)

        self.detector = HandDetector()
        self.classifier = SignClassifier(model_path=MODEL_PATH)

        self.cap = None
        self.is_running = False
        self.mode = "recognize"  # "recognize" or "collect"
        self.collect_label = "A"
        self.sentence = []

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI Construction ──────────────────────────────────────────────

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")

        # Main container
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left panel — camera feed
        left_frame = ttk.LabelFrame(main_frame, text="Camera Feed", padding=5)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        self.canvas = tk.Canvas(left_frame, width=640, height=480, bg="black")
        self.canvas.pack()

        # Camera controls
        cam_controls = ttk.Frame(left_frame)
        cam_controls.pack(fill=tk.X, pady=5)

        self.btn_start = ttk.Button(
            cam_controls, text="▶  Start Camera", command=self._start_camera
        )
        self.btn_start.pack(side=tk.LEFT, padx=2)

        self.btn_stop = ttk.Button(
            cam_controls, text="⏹  Stop Camera", command=self._stop_camera,
            state=tk.DISABLED,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=2)

        # Right panel — controls and output
        right_frame = ttk.Frame(main_frame, padding=5)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))

        # Mode selector
        mode_frame = ttk.LabelFrame(right_frame, text="Mode", padding=5)
        mode_frame.pack(fill=tk.X, pady=(0, 10))

        self.mode_var = tk.StringVar(value="recognize")
        ttk.Radiobutton(
            mode_frame, text="Recognize Signs", variable=self.mode_var,
            value="recognize", command=self._switch_mode,
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            mode_frame, text="Collect Training Data", variable=self.mode_var,
            value="collect", command=self._switch_mode,
        ).pack(anchor=tk.W)

        # Recognition output
        self.recog_frame = ttk.LabelFrame(
            right_frame, text="Recognition", padding=5
        )
        self.recog_frame.pack(fill=tk.X, pady=(0, 10))

        self.lbl_prediction = ttk.Label(
            self.recog_frame, text="—", font=("Helvetica", 48, "bold"),
            anchor=tk.CENTER,
        )
        self.lbl_prediction.pack(pady=5)

        self.lbl_confidence = ttk.Label(
            self.recog_frame, text="Confidence: —", anchor=tk.CENTER
        )
        self.lbl_confidence.pack()

        # Sentence builder
        sentence_frame = ttk.LabelFrame(right_frame, text="Sentence", padding=5)
        sentence_frame.pack(fill=tk.X, pady=(0, 10))

        self.lbl_sentence = ttk.Label(
            sentence_frame, text="", wraplength=200, font=("Helvetica", 14)
        )
        self.lbl_sentence.pack(pady=5)

        sentence_btns = ttk.Frame(sentence_frame)
        sentence_btns.pack(fill=tk.X)

        ttk.Button(
            sentence_btns, text="Add Space", command=self._add_space
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(
            sentence_btns, text="Backspace", command=self._backspace
        ).pack(side=tk.LEFT, padx=2)
        ttk.Button(
            sentence_btns, text="Clear", command=self._clear_sentence
        ).pack(side=tk.LEFT, padx=2)

        # Data collection controls
        self.collect_frame = ttk.LabelFrame(
            right_frame, text="Data Collection", padding=5
        )
        self.collect_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(self.collect_frame, text="Select letter:").pack(anchor=tk.W)

        letter_frame = ttk.Frame(self.collect_frame)
        letter_frame.pack(fill=tk.X, pady=5)

        self.letter_var = tk.StringVar(value="A")
        letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.letter_combo = ttk.Combobox(
            letter_frame, textvariable=self.letter_var, values=letters,
            state="readonly", width=5,
        )
        self.letter_combo.pack(side=tk.LEFT, padx=2)

        self.btn_capture = ttk.Button(
            letter_frame, text="Capture Sample", command=self._capture_sample,
        )
        self.btn_capture.pack(side=tk.LEFT, padx=2)

        self.lbl_dataset_info = ttk.Label(self.collect_frame, text="No data yet")
        self.lbl_dataset_info.pack(anchor=tk.W, pady=5)

        ttk.Button(
            self.collect_frame, text="Train Model", command=self._train_model,
        ).pack(fill=tk.X, pady=2)

        self._update_dataset_info()
        self._switch_mode()

    # ── Camera ───────────────────────────────────────────────────────

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam. Make sure a camera is connected.")
            return

        self.is_running = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self._update_frame()

    def _stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.canvas.delete("all")

    def _update_frame(self):
        if not self.is_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.detector.detect(frame_rgb)
        frame_rgb = self.detector.draw_landmarks(frame_rgb, results)

        landmarks_list = self.detector.extract_landmarks(results)

        if landmarks_list and self.mode_var.get() == "recognize":
            features = self.detector.extract_feature_vector(landmarks_list[0])
            label, confidence = self.classifier.predict(features)

            if label and confidence > 0.6:
                self.lbl_prediction.config(text=label)
                self.lbl_confidence.config(
                    text=f"Confidence: {confidence:.1%}"
                )

                bbox = self.detector.get_bounding_box(
                    landmarks_list[0], frame_rgb.shape
                )
                cv2.rectangle(
                    frame_rgb,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame_rgb,
                    f"{label} ({confidence:.0%})",
                    (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
            else:
                self.lbl_prediction.config(text="—")
                self.lbl_confidence.config(text="Confidence: —")

        # Store latest landmarks for data collection
        self._latest_landmarks = landmarks_list

        # Display frame on canvas
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480))
        self._photo = ImageTk.PhotoImage(image=img)
        self.canvas.create_image(0, 0, image=self._photo, anchor=tk.NW)

        self.root.after(30, self._update_frame)

    # ── Mode Switching ───────────────────────────────────────────────

    def _switch_mode(self):
        mode = self.mode_var.get()
        if mode == "recognize":
            self.recog_frame.pack(fill=tk.X, pady=(0, 10))
            self.collect_frame.pack_forget()
        else:
            self.collect_frame.pack(fill=tk.X, pady=(0, 10))
            self.recog_frame.pack_forget()

    # ── Sentence Builder ─────────────────────────────────────────────

    def _add_letter(self, letter):
        self.sentence.append(letter)
        self.lbl_sentence.config(text="".join(self.sentence))

    def _add_space(self):
        self.sentence.append(" ")
        self.lbl_sentence.config(text="".join(self.sentence))

    def _backspace(self):
        if self.sentence:
            self.sentence.pop()
            self.lbl_sentence.config(text="".join(self.sentence))

    def _clear_sentence(self):
        self.sentence.clear()
        self.lbl_sentence.config(text="")

    # ── Data Collection ──────────────────────────────────────────────

    def _capture_sample(self):
        if not hasattr(self, "_latest_landmarks") or not self._latest_landmarks:
            messagebox.showwarning(
                "No Hand Detected",
                "Show your hand to the camera before capturing.",
            )
            return

        label = self.letter_var.get()
        features = self.detector.extract_feature_vector(self._latest_landmarks[0])
        save_sample(label, features)
        self._update_dataset_info()

    def _update_dataset_info(self):
        stats = get_dataset_stats()
        if not stats:
            self.lbl_dataset_info.config(text="No data collected yet")
            return

        text = f"Total: {stats['total_samples']} samples, {stats['num_classes']} classes"
        self.lbl_dataset_info.config(text=text)

    def _train_model(self):
        features, labels = load_dataset()

        if len(features) == 0:
            messagebox.showwarning(
                "No Data", "Collect training data before training."
            )
            return

        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            messagebox.showwarning(
                "Not Enough Classes",
                "Collect data for at least 2 different letters.",
            )
            return

        min_samples = min(np.bincount(np.searchsorted(unique_labels, labels)))
        if min_samples < 3:
            messagebox.showwarning(
                "Not Enough Samples",
                "Collect at least 3 samples per letter.",
            )
            return

        result = self.classifier.train(features, labels)
        self.classifier.save()
        messagebox.showinfo(
            "Training Complete",
            f"Accuracy: {result['accuracy']:.1%}\n\n{result['report']}",
        )

    # ── Lifecycle ────────────────────────────────────────────────────

    def _on_close(self):
        self._stop_camera()
        self.detector.release()
        self.root.destroy()

    def run(self):
        """Start the application main loop."""
        self.root.mainloop()
