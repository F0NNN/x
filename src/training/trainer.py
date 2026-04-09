"""Base trainer with common training loop logic."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from src.utils.logging import get_logger

logger = get_logger(__name__)


class BaseTrainer:
    """Base trainer with training loop, checkpointing, and logging."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        epochs: int = 10,
        warmup_steps: int = 1000,
        device: str = "cuda",
        checkpoint_dir: str = "checkpoints",
        grad_clip: float = 1.0,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.grad_clip = grad_clip

        self.optimizer = AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        total_steps = len(train_loader) * epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=lr,
            total_steps=total_steps,
            pct_start=min(warmup_steps / total_steps, 0.1),
        )

        self.global_step = 0
        self.best_val_metric = float("-inf")

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Override in subclass. Returns dict of metric name -> value."""
        raise NotImplementedError

    def val_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Override in subclass."""
        raise NotImplementedError

    def _to_device(self, batch: dict) -> dict:
        """Move batch tensors to device."""
        result = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(self.device)
            elif isinstance(v, dict):
                result[k] = self._to_device(v)
            else:
                result[k] = v
        return result

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        epoch_metrics: dict[str, list[float]] = {}

        for batch_idx, batch in enumerate(self.train_loader):
            batch = self._to_device(batch)

            self.optimizer.zero_grad()
            metrics = self.train_step(batch)

            # Gradient clipping
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1

            for k, v in metrics.items():
                epoch_metrics.setdefault(k, []).append(v)

            if self.global_step % 100 == 0:
                avg = {k: sum(v[-100:]) / len(v[-100:]) for k, v in epoch_metrics.items()}
                logger.info("train.step", step=self.global_step, epoch=epoch, **avg)

        return {k: sum(v) / len(v) for k, v in epoch_metrics.items()}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}

        self.model.eval()
        val_metrics: dict[str, list[float]] = {}

        for batch in self.val_loader:
            batch = self._to_device(batch)
            metrics = self.val_step(batch)
            for k, v in metrics.items():
                val_metrics.setdefault(k, []).append(v)

        return {k: sum(v) / len(v) for k, v in val_metrics.items()}

    def save_checkpoint(self, path: Path, metrics: dict[str, float]) -> None:
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "metrics": metrics,
        }, path)
        logger.info("checkpoint.saved", path=str(path))

    def train(self, val_metric_key: str = "val_loss") -> None:
        """Full training loop."""
        for epoch in range(self.epochs):
            train_metrics = self.train_epoch(epoch)
            logger.info("train.epoch_done", epoch=epoch, **train_metrics)

            val_metrics = self.validate()
            if val_metrics:
                logger.info("val.epoch_done", epoch=epoch, **val_metrics)

            # Save best model
            val_score = val_metrics.get(val_metric_key, -train_metrics.get("loss", 0))
            if val_metric_key == "val_loss":
                val_score = -val_score  # lower loss = better

            if val_score > self.best_val_metric:
                self.best_val_metric = val_score
                self.save_checkpoint(
                    self.checkpoint_dir / "best_model.pt", {**train_metrics, **val_metrics}
                )

            # Save latest
            self.save_checkpoint(
                self.checkpoint_dir / f"epoch_{epoch}.pt", {**train_metrics, **val_metrics}
            )
