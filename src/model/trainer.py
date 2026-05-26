"""Training logic for the sign language model with AMP, early stopping, and TensorBoard."""

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.model.network import SignLanguageModel
from src.utils.logger import setup_logger


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 15, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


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
        self.grad_clip = self.config.get("grad_clip", 1.0)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=self.lr,
                               weight_decay=self.config.get("weight_decay", 0.0001))
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)

        # AMP mixed precision
        self.use_amp = self.config.get("use_amp", True) and self.device.type == "cuda"
        self.scaler = GradScaler(self.device.type, enabled=self.use_amp)

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.get("early_stopping_patience", 15)
        )

        # TensorBoard
        log_dir = self.config.get("tensorboard_dir", "runs")
        self.writer = SummaryWriter(log_dir=log_dir)

        self.logger = setup_logger("trainer")
        self.best_acc = 0.0
        self.start_epoch = 1

    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch with AMP."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs}")
        for data, target in pbar:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()

            with autocast(self.device.type, enabled=self.use_amp):
                output = self.model(data)
                loss = self.criterion(output, target)

            self.scaler.scale(loss).backward()

            # Gradient clipping
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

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

            with autocast(self.device.type, enabled=self.use_amp):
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
                "num_classes": self.config.get("num_classes", 330),
            }, path)
            self.logger.info(f"Best model saved with accuracy: {val_acc:.4f}")

    def train(self):
        """Full training loop with AMP, early stopping, and TensorBoard."""
        self.logger.info(
            f"Training on {self.device} for {self.epochs} epochs | "
            f"AMP: {self.use_amp} | Grad clip: {self.grad_clip}"
        )

        try:
            for epoch in range(self.start_epoch, self.epochs + 1):
                t0 = time.time()
                train_metrics = self.train_epoch(epoch)
                val_metrics = self.validate()
                self.scheduler.step()
                elapsed = time.time() - t0

                # Log to console
                msg = (
                    f"Epoch {epoch} ({elapsed:.1f}s): "
                    f"Train Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.4f}"
                )
                if val_metrics:
                    msg += f" | Val Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.4f}"
                self.logger.info(msg)

                # Log to TensorBoard
                self.writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
                self.writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
                if val_metrics:
                    self.writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
                    self.writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
                self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)

                # Save best
                if val_metrics:
                    self.save_best(epoch, val_metrics["accuracy"])

                    # Early stopping
                    if self.early_stopping.step(val_metrics["loss"]):
                        self.logger.info(f"Early stopping at epoch {epoch}")
                        break

                # Periodic checkpoint
                if epoch % 10 == 0:
                    self.save_checkpoint(epoch, {**train_metrics, **val_metrics})

        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")

        self.writer.close()
        self.logger.info(f"Training complete. Best val accuracy: {self.best_acc:.4f}")
