"""Preprocess raw video data into landmark sequences."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.landmarks.landmark_extractor import LandmarkExtractor


def preprocess_video(video_path: str, extractor: LandmarkExtractor,
                     sequence_length: int = 15) -> np.ndarray | None:
    """Extract landmark sequence from a video file.

    Returns:
        (T, 21, 3) array or None if no hands detected
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        landmarks = extractor.extract(frame)
        if landmarks is not None:
            frames.append(landmarks)

    cap.release()

    if len(frames) < 3:
        return None

    sequence = np.array(frames)

    # Resample to fixed length
    if len(sequence) != sequence_length:
        indices = np.linspace(0, len(sequence) - 1, sequence_length).astype(int)
        sequence = sequence[indices]

    return sequence


def preprocess_raw_data(raw_dir: str = "data/raw", output_dir: str = "data/processed",
                        sequence_length: int = 15):
    """Preprocess all raw data.

    Expected raw structure:
        raw_dir/
            000/
                video_001.mp4
                video_002.mp4
            001/
                ...

    Output structure:
        output_dir/
            000/
                sample_001.npy   # (T, 21, 3)
                sample_002.npy
            001/
                ...
    """
    raw_path = Path(raw_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    extractor = LandmarkExtractor()

    # Check if raw data is .npy (from collect_data.py) or .mp4
    total = 0
    for class_dir in tqdm(sorted(raw_path.iterdir()), desc="Classes"):
        if not class_dir.is_dir():
            continue

        out_class_dir = output_path / class_dir.name
        out_class_dir.mkdir(exist_ok=True)

        # Handle .npy files (direct from collection)
        for np_file in sorted(class_dir.glob("*.npy")):
            out_file = out_class_dir / np_file.name
            if not out_file.exists():
                data = np.load(str(np_file))
                if data.shape[0] != sequence_length:
                    indices = np.linspace(0, data.shape[0] - 1, sequence_length).astype(int)
                    data = data[indices]
                np.save(str(out_file), data)
                total += 1

        # Handle .mp4 files
        for video_file in sorted(class_dir.glob("*.mp4")):
            out_file = out_class_dir / video_file.with_suffix(".npy").name
            if not out_file.exists():
                sequence = preprocess_video(str(video_file), extractor, sequence_length)
                if sequence is not None:
                    np.save(str(out_file), sequence)
                    total += 1

    print(f"[DONE] Processed {total} samples to {output_dir}")


if __name__ == "__main__":
    preprocess_raw_data()
