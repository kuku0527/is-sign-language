"""Training entry point."""

import sys
from pathlib import Path

import yaml
from torch.utils.data import DataLoader, random_split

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

    # Train/val split
    val_size = max(1, int(len(dataset) * 0.15))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=train_config["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=train_config["batch_size"],
                            shuffle=False, num_workers=4, pin_memory=True)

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

    # Train
    trainer = Trainer(model, train_loader, val_loader, train_config)
    trainer.train()


if __name__ == "__main__":
    main()
