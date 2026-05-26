"""Flask Web Application for IS Sign Language Recognition."""

import base64
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO, emit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.hand_detector import HandDetector
from src.landmarks.landmark_extractor import LandmarkExtractor
from src.model.predictor import Predictor
from src.translate.translator import Translator

app = Flask(__name__)
app.config["SECRET_KEY"] = "is-sign-language-2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Load config
with open("config/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Initialize modules
detector = HandDetector(
    model_path=config["detection"]["model"],
    confidence=config["detection"]["confidence_threshold"],
)
extractor = LandmarkExtractor(
    max_hands=config["landmarks"]["max_hands"],
    min_detection_confidence=config["landmarks"]["min_detection_confidence"],
)
translator = Translator(voice=config["tts"]["voice"])

# Load model
predictor = None
model_path = "checkpoints/best_model.pth"
if Path(model_path).exists():
    predictor = Predictor(model_path, config=config)
    print(f"[INFO] Model loaded: {model_path}")
else:
    print("[WARN] No trained model found. Running in demo mode.")

# Global state
landmark_buffer = deque(maxlen=config["sequence"]["length"])
history = []
current_result = {"zh": "等待识别...", "en": "Waiting...", "confidence": 0}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "model_loaded": predictor is not None,
        "vocab_classes": 330,
        "history_count": len(history),
    })


@app.route("/api/history")
def get_history():
    return jsonify(history[-50:])


@app.route("/api/clear_history", methods=["POST"])
def clear_history():
    history.clear()
    return jsonify({"status": "ok"})


@socketio.on("frame")
def handle_frame(data):
    """Process a video frame from the client."""
    global current_result

    try:
        # Decode base64 image
        img_data = base64.b64decode(data["image"].split(",")[1])
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        # Detect hands
        hands = detector.detect(frame)
        hand_info = []
        landmarks_list = []

        for hand in hands:
            bbox = hand["bbox"]
            landmarks = extractor.extract(frame, bbox)
            landmark_buffer.append(landmarks)
            landmarks_list.append(landmarks.tolist())

            hand_info.append({
                "bbox": bbox,
                "confidence": hand["confidence"],
                "label": hand["hand_label"],
            })

        # Predict
        result = None
        if predictor and len(landmark_buffer) >= config["sequence"]["length"]:
            sequence = np.array(list(landmark_buffer))
            result = predictor.predict_single(sequence)

        if result:
            current_result = {
                "zh": result["zh"],
                "en": result["en"],
                "confidence": result["confidence"],
                "timestamp": time.strftime("%H:%M:%S"),
            }
            history.append(current_result)

        emit("result", {
            "hands": hand_info,
            "landmarks": landmarks_list,
            "prediction": current_result,
            "buffer_size": len(landmark_buffer),
        })

    except Exception as e:
        emit("error", {"message": str(e)})


def generate_frames():
    """Generate video frames for streaming."""
    cap = cv2.VideoCapture(config["camera"]["device_id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera"]["height"])

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Detect and draw
        hands = detector.detect(frame)
        for hand in hands:
            bbox = hand["bbox"]
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw current result
        if current_result.get("zh") and current_result["zh"] != "等待识别...":
            text = f"{current_result['zh']} ({current_result['confidence']:.0%})"
            cv2.putText(frame, text, (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    cap.release()


@app.route("/video_feed")
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


def main():
    print("[INFO] Starting Flask web server...")
    print("[INFO] Open http://localhost:5000 in your browser")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
