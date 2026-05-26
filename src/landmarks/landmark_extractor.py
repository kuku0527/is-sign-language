"""MediaPipe-based hand landmark extraction."""

import numpy as np
import mediapipe as mp


class LandmarkExtractor:
    """Extract 21 hand landmarks from video frames using MediaPipe."""

    def __init__(self, max_hands: int = 2, min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        self.max_hands = max_hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def extract(self, frame: np.ndarray, bbox: list[int] = None) -> np.ndarray:
        """Extract landmarks from a frame, optionally within a bounding box.

        Args:
            frame: BGR image (H, W, 3)
            bbox: Optional [x1, y1, x2, y2] bounding box to crop

        Returns:
            landmarks: (21, 3) array of (x, y, z) normalized to [-1, 1]
            Returns zeros if no hand detected
        """
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            h, w = frame.shape[:2]
            # Add padding
            pad = 20
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            frame = frame[y1:y2, x1:x2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:
            return np.zeros((21, 3), dtype=np.float32)

        # Take the first detected hand
        hand = results.multi_hand_landmarks[0]
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)

        # Normalize to [-1, 1] relative to wrist (landmark 0)
        wrist = landmarks[0]
        landmarks = landmarks - wrist
        # Scale normalization
        max_val = np.max(np.abs(landmarks))
        if max_val > 0:
            landmarks = landmarks / max_val

        return landmarks

    def extract_both_hands(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract landmarks for both hands.

        Returns:
            (left_landmarks, right_landmarks): Each (21, 3), zeros if not detected
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        left = np.zeros((21, 3), dtype=np.float32)
        right = np.zeros((21, 3), dtype=np.float32)

        if not results.multi_hand_landmarks:
            return left, right

        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            lm = np.array([[p.x, p.y, p.z] for p in hand_landmarks.landmark], dtype=np.float32)
            # Normalize
            wrist = lm[0]
            lm = lm - wrist
            max_val = np.max(np.abs(lm))
            if max_val > 0:
                lm = lm / max_val

            label = handedness.classification[0].label
            if label == "Left":
                left = lm
            else:
                right = lm

        return left, right

    def __del__(self):
        if hasattr(self, 'hands'):
            self.hands.close()


import cv2
