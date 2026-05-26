"""Model evaluation script."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import ISSignDataset
from src.model.predictor import Predictor


def evaluate(model_path: str = "checkpoints/best_model.pth",
             config_path: str = "config/config.yaml",
             data_dir: str = "data/processed"):
    """Evaluate model on test data."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with open("data/vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)["vocab"]

    # Load dataset
    dataset = ISSignDataset(
        data_dir=data_dir,
        vocab_path="data/vocab.json",
        sequence_length=config["sequence"]["length"],
        augment=False,
    )

    if len(dataset) == 0:
        print("[ERROR] No evaluation data found")
        return

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    # Load model
    predictor = Predictor(model_path, config=config)

    all_preds = []
    all_labels = []

    print(f"[INFO] Evaluating {len(dataset)} samples...")

    for data, labels in loader:
        for i in range(data.size(0)):
            seq = data[i].numpy()
            results = predictor.predict(seq)
            if results:
                all_preds.append(results[0]["class_id"])
            else:
                all_preds.append(-1)
            all_labels.append(int(labels[i]))

    # Metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = np.mean(all_preds == all_labels)
    print(f"\nAccuracy: {accuracy:.4f}")

    # Per-class report
    label_names = []
    for i in sorted(set(all_labels)):
        info = vocab.get(str(i), {"zh": f"class_{i}"})
        label_names.append(info.get("zh", f"class_{i}"))

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                labels=sorted(set(all_labels)),
                                target_names=label_names[:len(set(all_labels))],
                                zero_division=0))


if __name__ == "__main__":
    evaluate()
