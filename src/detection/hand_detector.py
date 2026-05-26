"""YOLOv11-based hand detection module."""

import numpy as np
import torch
from ultralytics import YOLO


class HandDetector:
    """Detect hands in video frames using YOLOv11."""

    def __init__(self, model_path: str = "yolo11n.pt", confidence: float = 0.7, iou: float = 0.45, device: str = None):
        self.confidence = confidence
        self.iou = iou
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        # COCO class 0 = person; we use a hand-specific fine-tuned model if available
        # For now, detect hands via a dedicated hand detection model or crop from person bbox
        self.hand_model = None

    def load_hand_model(self, model_path: str):
        """Load a hand-specific YOLO model."""
        self.hand_model = YOLO(model_path)

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Detect hands in a frame.

        Returns:
            List of dicts with keys: bbox (x1,y1,x2,y2), confidence, hand_label (left/right)
        """
        results = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )

        hands = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().astype(int)
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])

                # Map class to hand label
                label = "right" if cls_id == 0 else "left"

                hands.append({
                    "bbox": bbox.tolist(),
                    "confidence": conf,
                    "hand_label": label,
                })

        # Sort by confidence descending
        hands.sort(key=lambda x: x["confidence"], reverse=True)
        return hands[:2]  # Return at most 2 hands

    def detect_simple(self, frame: np.ndarray) -> list[list[int]]:
        """Simple detection returning only bboxes."""
        hands = self.detect(frame)
        return [h["bbox"] for h in hands]
