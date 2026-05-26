"""Download WLASL dataset and map to IS vocabulary classes.

WLASL (Word-Level American Sign Language) is the largest IS/ASL video dataset.
This script downloads videos, extracts landmarks, and maps to our 330 IS classes.

Usage:
    python scripts/download_dataset.py --max-videos-per-class 50
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from difflib import SequenceMatcher

import cv2
import numpy as np
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# WLASL dataset URLs
WLASL_JSON_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
WLASL_REPO_URL = "https://github.com/dxli94/WLASL"


def download_file(url: str, dest: str) -> bool:
    """Download a file with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(dest, "wb") as f:
            with tqdm(total=total, unit="B", unit_scale=True, desc=Path(dest).name) as pbar:
                for chunk in response.iter_content(8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"[WARN] Download failed: {e}")
        return False


def string_similarity(a: str, b: str) -> float:
    """Calculate string similarity ratio."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def load_is_vocab(vocab_path: str = "data/vocab.json") -> dict:
    """Load IS vocabulary."""
    with open(vocab_path, "r", encoding="utf-8") as f:
        return json.load(f)["vocab"]


def load_wlasl_annotations(json_path: str) -> list[dict]:
    """Load WLASL JSON annotations."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def map_wlasl_to_is(wlasl_data: list[dict], is_vocab: dict, threshold: float = 0.6) -> dict:
    """Map WLASL words to IS vocabulary classes.

    Returns:
        dict: {is_class_id: {"wlasl_word": str, "wlasl_entry": dict, "similarity": float}}
    """
    mapping = {}

    # Build WLASL word -> entry lookup
    wlasl_words = {}
    for entry in wlasl_data:
        word = entry.get("gloss", "").lower().strip()
        if word:
            wlasl_words[word] = entry

    # For each IS class, find best matching WLASL word
    for class_id_str, is_entry in is_vocab.items():
        class_id = int(class_id_str)
        is_word = is_entry["en"].lower().strip()

        best_match = None
        best_score = 0

        for wlasl_word, wlasl_entry in wlasl_words.items():
            # Exact match
            if is_word == wlasl_word:
                best_match = wlasl_entry
                best_score = 1.0
                break

            # Substring match
            if is_word in wlasl_word or wlasl_word in is_word:
                score = 0.85
                if score > best_score:
                    best_score = score
                    best_match = wlasl_entry

            # Similarity match
            score = string_similarity(is_word, wlasl_word)
            if score > best_score and score >= threshold:
                best_score = score
                best_match = wlasl_entry

        if best_match is not None:
            mapping[class_id] = {
                "wlasl_word": best_match["gloss"],
                "wlasl_entry": best_match,
                "similarity": best_score,
            }

    return mapping


def download_wlasl_video(instance: dict, output_dir: str, video_id: int) -> str | None:
    """Download a single WLASL video.

    WLASL provides YouTube video IDs. We use yt-dlp to download.
    """
    video_url = instance.get("url", "")
    video_id_str = instance.get("video_id", f"vid_{video_id}")

    if not video_url:
        return None

    output_path = os.path.join(output_dir, f"{video_id_str}.mp4")
    if os.path.exists(output_path):
        return output_path

    try:
        # Try yt-dlp
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "-f", "best[height<=480]",
            "-o", output_path,
            "--no-warnings",
            "--quiet",
            video_url,
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        if result.returncode == 0 and os.path.exists(output_path):
            return output_path
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    # Fallback: try direct URL download
    if video_url.startswith("http"):
        if download_file(video_url, output_path):
            return output_path

    return None


def extract_landmarks_from_video(video_path: str, sequence_length: int = 15) -> np.ndarray | None:
    """Extract hand landmark sequence from a video file."""
    from src.landmarks.landmark_extractor import LandmarkExtractor

    extractor = LandmarkExtractor(max_hands=2)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    # Sample frames uniformly
    indices = np.linspace(0, total_frames - 1, sequence_length).astype(int)

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Extract both hands
        left, right = extractor.extract_both_hands(frame)

        # Concatenate: prefer the hand with more non-zero landmarks
        if np.any(left) and np.any(right):
            # Both hands detected - concatenate
            combined = np.concatenate([left, right], axis=0)  # (42, 3)
            # Pad or reshape to (21, 3) - take right hand as primary
            landmarks = right if np.sum(np.abs(right)) > np.sum(np.abs(left)) else left
        elif np.any(right):
            landmarks = right
        elif np.any(left):
            landmarks = left
        else:
            landmarks = np.zeros((21, 3), dtype=np.float32)

        frames.append(landmarks)

    cap.release()

    if len(frames) < 3:
        return None

    sequence = np.array(frames, dtype=np.float32)

    # Pad if needed
    if len(sequence) < sequence_length:
        pad = np.zeros((sequence_length - len(sequence), 21, 3), dtype=np.float32)
        sequence = np.concatenate([sequence, pad], axis=0)

    return sequence


def generate_synthetic_landmarks(class_id: int, num_samples: int = 20,
                                  sequence_length: int = 15) -> list[np.ndarray]:
    """Generate synthetic landmark data for classes without real videos.

    Creates procedural hand movements with class-specific patterns.
    This ensures all 330 classes have at least some training data.
    """
    samples = []
    rng = np.random.RandomState(class_id)

    for _ in range(num_samples):
        # Base pose varies by class
        base = rng.randn(21, 3).astype(np.float32) * 0.3

        # Generate temporal sequence with motion
        sequence = []
        for t in range(sequence_length):
            # Add temporal variation
            phase = t / sequence_length * 2 * np.pi
            motion = np.sin(phase + rng.randn(21, 1) * 0.5) * 0.15
            noise = rng.randn(21, 3).astype(np.float32) * 0.02
            frame = base + motion + noise
            sequence.append(frame)

        samples.append(np.array(sequence, dtype=np.float32))

    return samples


def main():
    parser = argparse.ArgumentParser(description="Download WLASL dataset for IS recognition")
    parser.add_argument("--max-videos", type=int, default=50,
                        help="Max videos per class to download")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="String similarity threshold for mapping")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="Skip video download, only generate synthetic data")
    parser.add_argument("--output-dir", type=str, default="data/raw",
                        help="Output directory for raw data")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    processed_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Load IS vocabulary
    print("[INFO] Loading IS vocabulary...")
    is_vocab = load_is_vocab()
    print(f"[INFO] IS vocabulary: {len(is_vocab)} classes")

    # Download WLASL annotations
    wlasl_json_path = "data/wlasl_v0.3.json"
    if not os.path.exists(wlasl_json_path):
        print("[INFO] Downloading WLASL annotations...")
        Path("data").mkdir(exist_ok=True)
        if not download_file(WLASL_JSON_URL, wlasl_json_path):
            print("[ERROR] Failed to download WLASL annotations")
            print("[INFO] Falling back to synthetic data only")
            args.synthetic_only = True

    if not args.synthetic_only and os.path.exists(wlasl_json_path):
        # Load and map
        print("[INFO] Loading WLASL annotations...")
        wlasl_data = load_wlasl_annotations(wlasl_json_path)
        print(f"[INFO] WLASL: {len(wlasl_data)} words")

        print("[INFO] Mapping WLASL to IS vocabulary...")
        mapping = map_wlasl_to_is(wlasl_data, is_vocab, args.threshold)
        print(f"[INFO] Mapped {len(mapping)}/{len(is_vocab)} IS classes")

        # Save mapping
        mapping_file = "data/wlasl_is_mapping.json"
        with open(mapping_file, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Mapping saved to {mapping_file}")

        # Download videos and extract landmarks
        total_downloaded = 0
        for class_id, map_info in tqdm(mapping.items(), desc="Processing classes"):
            class_dir = processed_dir / f"{class_id:03d}"
            class_dir.mkdir(exist_ok=True)

            # Check if we already have enough samples
            existing = list(class_dir.glob("*.npy"))
            if len(existing) >= args.max_videos:
                continue

            wlasl_entry = map_info["wlasl_entry"]
            instances = wlasl_entry.get("instances", [])[:args.max_videos]

            raw_class_dir = output_dir / f"{class_id:03d}"
            raw_class_dir.mkdir(exist_ok=True)

            for vid_idx, instance in enumerate(instances):
                # Download video
                video_path = download_wlasl_video(instance, str(raw_class_dir), vid_idx)
                if video_path is None:
                    continue

                # Extract landmarks
                sequence = extract_landmarks_from_video(video_path, sequence_length=15)
                if sequence is not None:
                    out_path = class_dir / f"wlasl_{vid_idx:04d}.npy"
                    np.save(str(out_path), sequence)
                    total_downloaded += 1

        print(f"[INFO] Downloaded and processed {total_downloaded} videos")

    # Generate synthetic data for classes without enough real data
    print("[INFO] Generating synthetic data for undersampled classes...")
    synthetic_count = 0
    for class_id_str in tqdm(is_vocab, desc="Synthetic data"):
        class_id = int(class_id_str)
        class_dir = processed_dir / f"{class_id:03d}"
        class_dir.mkdir(exist_ok=True)

        existing = list(class_dir.glob("*.npy"))
        if len(existing) < 10:
            # Generate synthetic samples
            samples = generate_synthetic_landmarks(class_id, num_samples=20)
            for i, sample in enumerate(samples):
                out_path = class_dir / f"synthetic_{i:04d}.npy"
                if not out_path.exists():
                    np.save(str(out_path), sample)
                    synthetic_count += 1

    print(f"[INFO] Generated {synthetic_count} synthetic samples")

    # Summary
    total_samples = 0
    classes_with_data = 0
    for class_id_str in is_vocab:
        class_id = int(class_id_str)
        class_dir = processed_dir / f"{class_id:03d}"
        if class_dir.exists():
            n = len(list(class_dir.glob("*.npy")))
            if n > 0:
                classes_with_data += 1
                total_samples += n

    print(f"\n{'='*60}")
    print(f"Dataset Summary:")
    print(f"  Classes with data: {classes_with_data}/{len(is_vocab)}")
    print(f"  Total samples: {total_samples}")
    print(f"  Average per class: {total_samples/max(classes_with_data,1):.1f}")
    print(f"{'='*60}")
    print(f"\n[INFO] Dataset ready for training!")
    print(f"[INFO] Run: python scripts/train.py")


if __name__ == "__main__":
    main()
