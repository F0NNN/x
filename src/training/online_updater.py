"""Incremental online learning for the ranking model.

Key design decisions:
- Only updates top 2 transformer layers + prediction heads (freeze backbone)
- Uses 1/10 of offline learning rate to prevent catastrophic forgetting
- Processes mini-batches from recent events every 10 minutes
- Syncs with offline model after daily full training
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW

from src.models.ranking.isolated_transformer import IsolatedTransformerRanker
from src.models.ranking.multi_task_heads import MultiTaskHeads
from src.training.losses import MultiTaskLoss
from src.utils.logging import get_logger

logger = get_logger(__name__)


class OnlineUpdater:
    """Performs incremental updates on the ranking model from streaming data."""

    def __init__(
        self,
        model: IsolatedTransformerRanker,
        base_lr: float = 5e-4,
        lr_scale: float = 0.1,
        frozen_layers: int = 4,  # freeze first N transformer layers
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device

        # Freeze backbone layers
        self._freeze_layers(frozen_layers)

        # Optimizer only for unfrozen parameters
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(trainable, lr=base_lr * lr_scale)

        self.criterion = MultiTaskLoss(
            binary_tasks=MultiTaskHeads.BINARY_TASKS,
            regression_tasks=MultiTaskHeads.REGRESSION_TASKS,
        )

        self.update_count = 0

    def _freeze_layers(self, num_frozen: int) -> None:
        """Freeze the first N transformer layers and the feature tokenizer."""
        # Freeze tokenizer
        for param in self.model.tokenizer.parameters():
            param.requires_grad = False

        # Freeze first N transformer layers
        for i, layer in enumerate(self.model.transformer.layers):
            if i < num_frozen:
                for param in layer.parameters():
                    param.requires_grad = False

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "online.frozen",
            trainable_params=trainable,
            total_params=total,
            frozen_ratio=f"{1 - trainable/total:.1%}",
        )

    def update(
        self,
        user_features: dict[str, torch.Tensor],
        candidate_features: list[dict[str, torch.Tensor]],
        labels: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """Perform a single incremental update step.

        Args:
            user_features: batched user feature tensors
            candidate_features: list of candidate feature dicts
            labels: task -> (B, K) ground truth

        Returns:
            Dict of loss metrics
        """
        self.model.train()

        # Move to device
        user_features = {k: v.to(self.device) for k, v in user_features.items()}
        candidate_features = [
            {k: v.to(self.device) for k, v in c.items()}
            for c in candidate_features
        ]
        labels = {k: v.to(self.device) for k, v in labels.items()}

        self.optimizer.zero_grad()
        result = self.model.forward_with_loss(user_features, candidate_features, labels)
        result["loss"].backward()

        nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], 1.0
        )
        self.optimizer.step()

        self.update_count += 1
        metrics = {"online_loss": result["loss"].item(), "update_count": self.update_count}
        for task, loss in result["task_losses"].items():
            metrics[f"online_loss_{task}"] = loss.item()

        if self.update_count % 10 == 0:
            logger.info("online.update", **metrics)

        return metrics

    def sync_from_offline(self, checkpoint_path: str | Path) -> None:
        """Sync model weights from daily offline training.

        Loads full model, then re-freezes backbone layers.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self._freeze_layers(4)
        self.update_count = 0
        logger.info("online.synced", checkpoint=str(checkpoint_path))

    def save(self, path: str | Path) -> None:
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "update_count": self.update_count,
        }, path)
