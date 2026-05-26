"""PyTorch Dataset for IS sign language recognition."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.augment import augment_sequence


class ISSignDataset(Dataset):
    """Dataset for International Sign language recognition.

    Expected directory structure:
        data_dir/
            class_000/
                sample_001.npy   # (T, 21, 3) landmark sequence
                sample_002.npy
            class_001/
                ...
    """

    def __init__(self, data_dir: str, vocab_path: str = "data/vocab.json",
                 sequence_length: int = 15, augment: bool = False):
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.augment = augment
        self.samples = []
        self.labels = []

        # Load vocab
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)["vocab"]

        # Scan data directory
        if self.data_dir.exists():
            for class_dir in sorted(self.data_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                label = int(class_dir.name)
                for np_file in sorted(class_dir.glob("*.npy")):
                    self.samples.append(str(np_file))
                    self.labels.append(label)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Get a sample.

        Returns:
            landmarks: (T, 21, 3) tensor
            label: class index
        """
        data = np.load(self.samples[idx]).astype(np.float32)

        # Pad or truncate to fixed length
        if data.shape[0] < self.sequence_length:
            # Pad with zeros
            pad = np.zeros((self.sequence_length - data.shape[0], 21, 3), dtype=np.float32)
            data = np.concatenate([data, pad], axis=0)
        elif data.shape[0] > self.sequence_length:
            # Uniform sampling
            indices = np.linspace(0, data.shape[0] - 1, self.sequence_length).astype(int)
            data = data[indices]

        if self.augment:
            data = augment_sequence(data)

        # Reshape to (1, T, 21, 3) for 3D-CNN input (channel=1)
        tensor = torch.from_numpy(data).unsqueeze(0)
        return tensor, self.labels[idx]

    def get_vocab_info(self, label: int) -> dict:
        """Get vocab info for a label."""
        return self.vocab.get(str(label), {"en": "unknown", "zh": "未知"})
