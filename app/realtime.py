"""Real-time IS sign language recognition application."""

import collections
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.hand_detector import HandDetector
from src.landmarks.landmark_extractor import LandmarkExtractor
from src.model.predictor import Predictor
from src.translate.translator import Translator


class RealtimeRecognizer:
    """Real-time sign language recognition pipeline."""

    def __init__(self, config_path: str = "config/config.yaml"):
        # Load config
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.sequence_length = self.config["sequence"]["length"]
        self.confidence_threshold = self.config["prediction"]["confidence_threshold"]

        # Initialize modules
        print("[INFO] Loading hand detector...")
        self.detector = HandDetector(
            model_path=self.config["detection"]["model"],
            confidence=self.config["detection"]["confidence_threshold"],
        )

        print("[INFO] Loading landmark extractor...")
        self.extractor = LandmarkExtractor(
            max_hands=self.config["landmarks"]["max_hands"],
            min_detection_confidence=self.config["landmarks"]["min_detection_confidence"],
        )

        print("[INFO] Loading translator...")
        self.translator = Translator(
            voice=self.config["tts"]["voice"],
            rate=self.config["tts"]["rate"],
        )

        # Model (optional - will work without trained model for demo)
        self.predictor = None
        model_path = Path(self.config["training"]["save_dir"]) / "best_model.pth"
        if model_path.exists():
            print("[INFO] Loading trained model...")
            self.predictor = Predictor(str(model_path), config=self.config)
        else:
            print("[WARN] No trained model found. Running in demo mode (detection + landmarks only).")

        # Landmark buffer
        self.landmark_buffer = collections.deque(maxlen=self.sequence_length)

        # Result display
        self.current_result = None
        self.result_display_time = 0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame through the pipeline."""
        h, w = frame.shape[:2]
        display = frame.copy()

        # Step 1: Hand detection
        hands = self.detector.detect(frame)

        for hand in hands:
            bbox = hand["bbox"]
            x1, y1, x2, y2 = bbox
            conf = hand["confidence"]
            label = hand["hand_label"]

            # Draw bbox
            color = (0, 255, 0) if label == "right" else (255, 0, 0)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Step 2: Extract landmarks
            landmarks = self.extractor.extract(frame, bbox)
            self.landmark_buffer.append(landmarks)

            # Draw landmarks on display
            for i in range(21):
                lx = int((landmarks[i, 0] + 1) / 2 * (x2 - x1) + x1)
                ly = int((landmarks[i, 1] + 1) / 2 * (y2 - y1) + y1)
                cv2.circle(display, (lx, ly), 3, (0, 255, 255), -1)

        # Step 3: Predict if we have enough frames
        if self.predictor and len(self.landmark_buffer) >= self.sequence_length:
            sequence = np.array(list(self.landmark_buffer))  # (T, 21, 3)
            result = self.predictor.predict_single(sequence)
            if result:
                self.current_result = result
                self.result_display_time = time.time()

        # Step 4: Display result
        if self.current_result and (time.time() - self.result_display_time) < 3.0:
            text = self.translator.format_result(self.current_result)
            cv2.putText(display, text, (10, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # Status bar
        status = f"Buffer: {len(self.landmark_buffer)}/{self.sequence_length}"
        cv2.putText(display, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return display

    def run(self):
        """Run the real-time recognition loop."""
        cam_config = self.config["camera"]
        cap = cv2.VideoCapture(cam_config["device_id"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_config["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_config["height"])
        cap.set(cv2.CAP_PROP_FPS, cam_config["fps"])

        if not cap.isOpened():
            print("[ERROR] Cannot open camera")
            return

        print("[INFO] Running real-time recognition. Press 'q' to quit.")
        print("[INFO] Press 's' to speak the current result.")

        fps_time = time.time()
        fps_count = 0
        fps = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Mirror
                frame = cv2.flip(frame, 1)

                # Process
                display = self.process_frame(frame)

                # FPS
                fps_count += 1
                if time.time() - fps_time >= 1.0:
                    fps = fps_count
                    fps_count = 0
                    fps_time = time.time()
                cv2.putText(display, f"FPS: {fps}", (display.shape[1] - 150, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("IS Sign Language Recognition", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s") and self.current_result:
                    print(f"[TTS] {self.current_result['zh']}")
                    self.translator.speak(self.current_result["zh"])

        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    recognizer = RealtimeRecognizer()
    recognizer.run()


if __name__ == "__main__":
    main()
