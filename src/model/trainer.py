"""Training logic for the sign language model."""

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model.network import SignLanguageModel
from src.utils.logger import setup_logger


class Trainer:
    """Train the sign language recognition model."""

    def __init__(self, model: SignLanguageModel, train_loader: DataLoader,
                 val_loader: DataLoader = None, config: dict = None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or {}

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.lr = self.config.get("learning_rate", 0.001)
        self.epochs = self.config.get("epochs", 100)
        self.save_dir = Path(self.config.get("save_dir", "checkpoints"))
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=self.lr,
                               weight_decay=self.config.get("weight_decay", 0.0001))
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)

        self.logger = setup_logger("trainer")
        self.best_acc = 0.0

    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.0 * correct / total:.2f}%",
            })

        return {
            "loss": total_loss / len(self.train_loader),
            "accuracy": correct / total,
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """Validate the model."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target)

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        acc = correct / total if total > 0 else 0
        return {
            "loss": total_loss / len(self.val_loader),
            "accuracy": acc,
        }

    def save_checkpoint(self, epoch: int, metrics: dict):
        """Save model checkpoint."""
        path = self.save_dir / f"model_epoch_{epoch}.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
        }, path)
        self.logger.info(f"Checkpoint saved: {path}")

    def save_best(self, epoch: int, val_acc: float):
        """Save best model if validation accuracy improves."""
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            path = self.save_dir / "best_model.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "val_accuracy": val_acc,
            }, path)
            self.logger.info(f"Best model saved with accuracy: {val_acc:.4f}")

    def train(self):
        """Full training loop."""
        self.logger.info(f"Training on {self.device} for {self.epochs} epochs")

        for epoch in range(1, self.epochs + 1):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            self.scheduler.step()

            self.logger.info(
                f"Epoch {epoch}: "
                f"Train Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.4f}"
                + (f" | Val Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.4f}" if val_metrics else "")
            )

            if val_metrics:
                self.save_best(epoch, val_metrics["accuracy"])

            # Save checkpoint every 10 epochs
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, {**train_metrics, **val_metrics})

        self.logger.info(f"Training complete. Best val accuracy: {self.best_acc:.4f}")
