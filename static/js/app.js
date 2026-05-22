/* ── ASL Sign Language Interpreter — Frontend ─────────────────────── */

let hands = null;
let camera = null;
let currentMode = "recognize";
let sentence = [];
let lastPrediction = null;
let isRunning = false;

const videoEl  = document.getElementById("webcam");
const canvasEl = document.getElementById("output-canvas");
const ctx      = canvasEl.getContext("2d");

/* ── MediaPipe Hands Setup ───────────────────────────────────────── */

function initMediaPipe() {
    hands = new Hands({
        locateFile: (file) =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`,
    });

    hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.7,
        minTrackingConfidence: 0.5,
    });

    hands.onResults(onHandResults);
}

/* ── Camera ──────────────────────────────────────────────────────── */

function startCamera() {
    if (isRunning) return;

    if (!hands) initMediaPipe();

    camera = new Camera(videoEl, {
        onFrame: async () => {
            await hands.send({ image: videoEl });
        },
        width: 640,
        height: 480,
    });

    camera.start().then(() => {
        isRunning = true;
        canvasEl.width = 640;
        canvasEl.height = 480;
        document.getElementById("camera-overlay").classList.add("hidden");
        document.getElementById("btn-start").disabled = true;
        document.getElementById("btn-stop").disabled = false;
        setStatus("Camera active", true);
    }).catch((err) => {
        showToast("Cannot access webcam: " + err.message, "error");
        setStatus("Camera error", false, true);
    });
}

function stopCamera() {
    if (camera) {
        camera.stop();
        camera = null;
    }
    isRunning = false;
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    document.getElementById("camera-overlay").classList.remove("hidden");
    document.getElementById("btn-start").disabled = false;
    document.getElementById("btn-stop").disabled = true;
    setStatus("Camera stopped", false);
}

/* ── Hand Results Callback ───────────────────────────────────────── */

function onHandResults(results) {
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

    // Mirror the canvas to match mirrored video
    ctx.save();
    ctx.translate(canvasEl.width, 0);
    ctx.scale(-1, 1);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        const landmarks = results.multiHandLandmarks[0];

        // Draw connections
        drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
            color: "rgba(108, 99, 255, 0.6)",
            lineWidth: 3,
        });
        // Draw landmarks
        drawLandmarks(ctx, landmarks, {
            color: "#6c63ff",
            lineWidth: 1,
            radius: 4,
        });

        ctx.restore();

        // Build array for backend
        const lmArray = landmarks.map((lm) => [lm.x, lm.y, lm.z]);

        if (currentMode === "recognize") {
            predictSign(lmArray);
        }

        // Store for data collection
        window._latestLandmarks = lmArray;
    } else {
        ctx.restore();
        window._latestLandmarks = null;

        if (currentMode === "recognize") {
            document.getElementById("predicted-letter").textContent = "—";
            document.getElementById("confidence-bar").style.width = "0%";
            document.getElementById("confidence-text").textContent = "Confidence: —";
        }
    }
}

/* ── Prediction ──────────────────────────────────────────────────── */

let predicting = false;

async function predictSign(landmarks) {
    if (predicting) return;
    predicting = true;

    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ landmarks }),
        });
        const data = await res.json();

        if (data.letter && data.confidence > 0.6) {
            document.getElementById("predicted-letter").textContent = data.letter;
            document.getElementById("confidence-bar").style.width =
                (data.confidence * 100) + "%";
            document.getElementById("confidence-text").textContent =
                "Confidence: " + (data.confidence * 100).toFixed(1) + "%";
            lastPrediction = data.letter;
        } else {
            document.getElementById("predicted-letter").textContent = "—";
            document.getElementById("confidence-bar").style.width = "0%";
            document.getElementById("confidence-text").textContent = "Confidence: —";
            lastPrediction = null;
        }
    } catch (err) {
        console.error("Prediction error:", err);
    }

    predicting = false;
}

/* ── Mode Switching ──────────────────────────────────────────────── */

function switchMode(mode) {
    currentMode = mode;

    document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t.dataset.mode === mode);
    });
    document.querySelectorAll(".panel").forEach((p) => {
        p.classList.remove("active");
    });
    document.getElementById("panel-" + mode).classList.add("active");

    if (mode === "collect") {
        loadStats();
    }
}

/* ── Sentence Builder ────────────────────────────────────────────── */

function addLetter() {
    if (!lastPrediction) {
        showToast("No letter detected", "error");
        return;
    }
    sentence.push(lastPrediction);
    updateSentenceDisplay();
}

function addSpace() {
    sentence.push(" ");
    updateSentenceDisplay();
}

function backspace() {
    sentence.pop();
    updateSentenceDisplay();
}

function clearSentence() {
    sentence = [];
    updateSentenceDisplay();
}

function updateSentenceDisplay() {
    const el = document.getElementById("sentence-display");
    if (sentence.length === 0) {
        el.innerHTML = '<span class="placeholder">Start signing to build a sentence...</span>';
    } else {
        el.textContent = sentence.join("");
    }
}

/* ── Data Collection ─────────────────────────────────────────────── */

async function captureSample() {
    if (!window._latestLandmarks) {
        showToast("No hand detected — show your hand to the camera", "error");
        return;
    }

    const label = document.getElementById("collect-letter").value;

    try {
        const res = await fetch("/api/collect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                label: label,
                landmarks: window._latestLandmarks,
            }),
        });
        const data = await res.json();

        if (data.status === "saved") {
            showToast(`Saved sample for "${label}" (total: ${data.total_samples})`, "success");
            loadStats();
        } else {
            showToast(data.error || "Failed to save", "error");
        }
    } catch (err) {
        showToast("Network error", "error");
    }
}

async function trainModel() {
    setStatus("Training model...", true);
    showToast("Training model — this may take a moment...", "success");

    try {
        const res = await fetch("/api/train", { method: "POST" });
        const data = await res.json();

        if (data.accuracy !== undefined) {
            showToast(
                `Training complete! Accuracy: ${(data.accuracy * 100).toFixed(1)}%`,
                "success"
            );
            setStatus("Model trained", true);
        } else {
            showToast(data.error || "Training failed", "error");
            setStatus("Training failed", false, true);
        }
    } catch (err) {
        showToast("Network error during training", "error");
        setStatus("Error", false, true);
    }
}

async function loadStats() {
    try {
        const res = await fetch("/api/stats");
        const data = await res.json();
        const el = document.getElementById("dataset-info");

        if (data.dataset && data.dataset.total_samples) {
            const stats = data.dataset;
            let html = `<strong>${stats.total_samples}</strong> samples, ` +
                       `<strong>${stats.num_classes}</strong> classes<br>`;

            const entries = Object.entries(stats.samples_per_class || {}).sort();
            if (entries.length > 0) {
                html += entries.map(([k, v]) => `${k}:${v}`).join(" &middot; ");
            }
            el.innerHTML = html;
        } else {
            el.textContent = "No data collected yet";
        }
    } catch (err) {
        document.getElementById("dataset-info").textContent = "Could not load stats";
    }
}

/* ── Status & Toast ──────────────────────────────────────────────── */

function setStatus(text, active, error) {
    document.getElementById("status-text").textContent = text;
    const ind = document.getElementById("status-indicator");
    ind.className = "status-indicator" + (active ? " active" : "") + (error ? " error" : "");
}

function showToast(message, type) {
    const existing = document.querySelectorAll(".toast");
    existing.forEach((t) => t.remove());

    const toast = document.createElement("div");
    toast.className = "toast " + (type || "");
    toast.textContent = message;
    document.body.appendChild(toast);

    setTimeout(() => toast.remove(), 3000);
}

/* ── Init ────────────────────────────────────────────────────────── */

(function init() {
    // Populate letter dropdown
    const select = document.getElementById("collect-letter");
    for (let i = 65; i <= 90; i++) {
        const opt = document.createElement("option");
        opt.value = String.fromCharCode(i);
        opt.textContent = String.fromCharCode(i);
        select.appendChild(opt);
    }

    loadStats();
})();
