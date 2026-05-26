"""Inference / prediction for sign language recognition."""

import json
from pathlib import Path

import numpy as np
import torch

from src.model.network import SignLanguageModel


class Predictor:
    """Run inference on landmark sequences."""

    def __init__(self, model_path: str, vocab_path: str = "data/vocab.json",
                 config: dict = None, device: str = None):
        self.config = config or {}
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.confidence_threshold = self.config.get("confidence_threshold", 0.8)
        self.top_k = self.config.get("top_k", 3)

        # Load vocab
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)["vocab"]

        # Load model
        model_config = self.config.get("model", {})
        self.model = SignLanguageModel(
            num_classes=model_config.get("num_classes", 330),
            d_model=model_config.get("d_model", 256),
            nhead=model_config.get("nhead", 8),
            num_encoder_layers=model_config.get("num_encoder_layers", 4),
            dim_feedforward=model_config.get("dim_feedforward", 512),
            dropout=model_config.get("dropout", 0.1),
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, sequence: np.ndarray) -> list[dict]:
        """Predict sign language class from a landmark sequence.

        Args:
            sequence: (T, 21, 3) or (1, T, 21, 3) landmark sequence

        Returns:
            List of {class_id, en, zh, confidence} sorted by confidence
        """
        if sequence.ndim == 3:
            sequence = sequence[np.newaxis, ...]  # Add channel dim

        if sequence.ndim == 4:
            sequence = sequence[np.newaxis, ...]  # Add batch dim

        tensor = torch.from_numpy(sequence.astype(np.float32)).to(self.device)

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1)

        # Get top-k
        top_probs, top_indices = probs[0].topk(self.top_k)

        results = []
        for prob, idx in zip(top_probs, top_indices):
            class_id = int(idx)
            conf = float(prob)
            info = self.vocab.get(str(class_id), {"en": "unknown", "zh": "未知"})
            results.append({
                "class_id": class_id,
                "en": info["en"],
                "zh": info["zh"],
                "confidence": conf,
            })

        return results

    def predict_single(self, sequence: np.ndarray) -> dict | None:
        """Predict the top-1 result if above threshold."""
        results = self.predict(sequence)
        if results and results[0]["confidence"] >= self.confidence_threshold:
            return results[0]
        return None
