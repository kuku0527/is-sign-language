"""Data collection script for IS sign language dataset."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.hand_detector import HandDetector
from src.landmarks.landmark_extractor import LandmarkExtractor


def collect_data(vocab_path: str = "data/vocab.json", config_path: str = "config/config.yaml",
                 output_dir: str = "data/raw"):
    """Collect sign language data from webcam.

    Controls:
        - Number keys 0-9 or type class ID to select class
        - SPACE to start/stop recording
        - 'n' to move to next class
        - 'q' to quit
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)["vocab"]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    detector = HandDetector(
        model_path=config["detection"]["model"],
        confidence=config["detection"]["confidence_threshold"],
    )
    extractor = LandmarkExtractor(
        max_hands=config["landmarks"]["max_hands"],
    )

    cap = cv2.VideoCapture(config["camera"]["device_id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera"]["height"])

    current_class = 0
    recording = False
    landmarks_buffer = []
    sample_count = 0

    print("=" * 60)
    print("IS Sign Language Data Collection")
    print("=" * 60)
    print("Controls:")
    print("  0-9: Select class by number")
    print("  +/-: Navigate classes")
    print("  SPACE: Start/Stop recording")
    print("  'n': Next class")
    print("  'q': Quit")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        # Get current class info
        class_info = vocab.get(str(current_class), {"en": "unknown", "zh": "未知"})
        class_dir = output_path / f"{current_class:03d}"
        class_dir.mkdir(exist_ok=True)

        # Detect and extract
        hands = detector.detect(frame)
        for hand in hands:
            bbox = hand["bbox"]
            x1, y1, x2, y2 = bbox
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

            landmarks = extractor.extract(frame, bbox)

            if recording:
                landmarks_buffer.append(landmarks)

            # Draw landmarks
            for i in range(21):
                lx = int((landmarks[i, 0] + 1) / 2 * (x2 - x1) + x1)
                ly = int((landmarks[i, 1] + 1) / 2 * (y2 - y1) + y1)
                cv2.circle(display, (lx, ly), 3, (0, 255, 255), -1)

        # UI
        y_offset = 30
        cv2.putText(display, f"Class: {current_class} - {class_info['zh']} ({class_info['en']})",
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y_offset += 35
        cv2.putText(display, f"Samples: {sample_count}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_offset += 30

        if recording:
            cv2.putText(display, "RECORDING...", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y_offset += 30
            cv2.putText(display, f"Frames: {len(landmarks_buffer)}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Data Collection", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord(" "):  # Toggle recording
            if not recording:
                recording = True
                landmarks_buffer = []
                print(f"[REC] Recording class {current_class} ({class_info['zh']})...")
            else:
                recording = False
                if len(landmarks_buffer) >= 5:
                    # Save sequence
                    sequence = np.array(landmarks_buffer)
                    sample_path = class_dir / f"sample_{sample_count:04d}.npy"
                    np.save(str(sample_path), sequence)
                    sample_count += 1
                    print(f"[SAVE] {sample_path} ({len(landmarks_buffer)} frames)")
                else:
                    print("[WARN] Too few frames, discarded")
                landmarks_buffer = []
        elif key == ord("n"):
            current_class += 1
            sample_count = 0
            if current_class >= 330:
                current_class = 0
            print(f"[NEXT] Class {current_class}: {vocab.get(str(current_class), {}).get('zh', '?')}")
        elif key == ord("+") or key == ord("="):
            current_class = min(current_class + 1, 329)
        elif key == ord("-"):
            current_class = max(current_class - 1, 0)
        elif key in range(ord("0"), ord("9") + 1):
            current_class = key - ord("0")

    cap.release()
    cv2.destroyAllWindows()
    print("[DONE] Data collection finished.")


if __name__ == "__main__":
    collect_data()
