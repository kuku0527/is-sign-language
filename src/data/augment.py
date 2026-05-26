"""Data augmentation for hand landmark sequences."""

import numpy as np


def random_rotation(landmarks: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Random rotation around z-axis."""
    angle = np.random.uniform(-max_angle, max_angle)
    rad = np.radians(angle)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    rotation = np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1],
    ], dtype=np.float32)
    return landmarks @ rotation.T


def random_scale(landmarks: np.ndarray, scale_range: tuple = (0.9, 1.1)) -> np.ndarray:
    """Random scaling."""
    scale = np.random.uniform(*scale_range)
    return landmarks * scale


def random_translate(landmarks: np.ndarray, max_shift: float = 0.05) -> np.ndarray:
    """Random translation."""
    shift = np.random.uniform(-max_shift, max_shift, size=(1, 1, 3)).astype(np.float32)
    return landmarks + shift


def random_noise(landmarks: np.ndarray, std: float = 0.01) -> np.ndarray:
    """Add Gaussian noise."""
    noise = np.random.normal(0, std, landmarks.shape).astype(np.float32)
    return landmarks + noise


def augment_sequence(sequence: np.ndarray) -> np.ndarray:
    """Apply random augmentations to a landmark sequence.

    Args:
        sequence: (T, 21, 3) landmark sequence

    Returns:
        Augmented sequence of same shape
    """
    seq = sequence.copy()

    if np.random.random() < 0.5:
        seq = random_rotation(seq)
    if np.random.random() < 0.5:
        seq = random_scale(seq)
    if np.random.random() < 0.5:
        seq = random_translate(seq)
    if np.random.random() < 0.3:
        seq = random_noise(seq)

    return seq
