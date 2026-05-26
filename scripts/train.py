"""Training entry point with stratified split."""

import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import ISSignDataset
from src.model.network import SignLanguageModel
from src.model.trainer import Trainer


def main(config_path: str = "config/config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_config = config["training"]
    model_config = config["model"]

    # Dataset
    dataset = ISSignDataset(
        data_dir="data/processed",
        vocab_path="data/vocab.json",
        sequence_length=config["sequence"]["length"],
        augment=True,
    )

    if len(dataset) == 0:
        print("[ERROR] No training data found in data/processed/")
        print("Run scripts/preprocess.py first to prepare data.")
        return

    print(f"[INFO] Dataset: {len(dataset)} samples")

    # Stratified train/val split
    labels = np.array(dataset.labels)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    # Disable augmentation for validation
    val_dataset.dataset = ISSignDataset(
        data_dir="data/processed",
        vocab_path="data/vocab.json",
        sequence_length=config["sequence"]["length"],
        augment=False,
    )
    # Re-create val subset from non-augment dataset
    val_dataset = Subset(val_dataset.dataset, val_idx)

    train_loader = DataLoader(train_dataset, batch_size=train_config["batch_size"],
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=train_config["batch_size"],
                            shuffle=False, num_workers=0, pin_memory=True)

    print(f"[INFO] Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Count actual classes in data
    train_labels = labels[train_idx]
    unique_classes = len(set(train_labels))
    print(f"[INFO] Classes in training data: {unique_classes}")

    # Model
    model = SignLanguageModel(
        num_classes=model_config["num_classes"],
        d_model=model_config["d_model"],
        nhead=model_config["nhead"],
        num_encoder_layers=model_config["num_encoder_layers"],
        dim_feedforward=model_config["dim_feedforward"],
        dropout=model_config["dropout"],
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model parameters: {total_params:,}")

    # Add num_classes to train config for checkpoint saving
    train_config["num_classes"] = model_config["num_classes"]

    # Train
    trainer = Trainer(model, train_loader, val_loader, train_config)
    trainer.train()


if __name__ == "__main__":
    main()
