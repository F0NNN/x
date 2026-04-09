"""Loss functions for retrieval and ranking training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """InfoNCE (NT-Xent) loss for contrastive learning.

    Used in two-tower retrieval training with in-batch negatives.
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, user_emb: torch.Tensor, item_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            user_emb: (B, D) L2-normalized user embeddings
            item_emb: (B, D) L2-normalized item embeddings

        Returns:
            Scalar loss (symmetric InfoNCE)
        """
        logits = torch.mm(user_emb, item_emb.t()) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_u2i = F.cross_entropy(logits, labels)
        loss_i2u = F.cross_entropy(logits.t(), labels)
        return (loss_u2i + loss_i2u) / 2


class MultiTaskLoss(nn.Module):
    """Weighted multi-task loss for ranking model.

    Supports:
    - BCE for binary classification tasks
    - Huber for regression tasks
    - Optional focal loss for imbalanced tasks
    - Uncertainty-based task weighting (Kendall et al.)
    """

    def __init__(
        self,
        binary_tasks: list[str],
        regression_tasks: list[str],
        use_uncertainty_weights: bool = False,
        focal_gamma: float = 0.0,
    ):
        super().__init__()
        self.binary_tasks = binary_tasks
        self.regression_tasks = regression_tasks
        self.focal_gamma = focal_gamma

        all_tasks = binary_tasks + regression_tasks
        if use_uncertainty_weights:
            # Learnable log-variance for uncertainty weighting
            self.log_vars = nn.ParameterDict({
                task: nn.Parameter(torch.zeros(1)) for task in all_tasks
            })
        else:
            self.log_vars = None

    def focal_bce(
        self, logits: torch.Tensor, targets: torch.Tensor, gamma: float
    ) -> torch.Tensor:
        """Binary focal loss for handling class imbalance."""
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - pt) ** gamma
        return (focal_weight * bce).mean()

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Args:
            predictions: task -> (B,) or (B, K) raw logits/values
            labels: task -> (B,) or (B, K) ground truth

        Returns:
            (total_loss, task_losses_dict)
        """
        task_losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)

        for task in self.binary_tasks:
            if task not in labels:
                continue
            if self.focal_gamma > 0:
                loss = self.focal_bce(predictions[task], labels[task], self.focal_gamma)
            else:
                loss = F.binary_cross_entropy_with_logits(predictions[task], labels[task])
            task_losses[task] = loss

        for task in self.regression_tasks:
            if task not in labels:
                continue
            loss = F.huber_loss(predictions[task], labels[task])
            task_losses[task] = loss

        # Apply uncertainty weighting or simple sum
        for task, loss in task_losses.items():
            if self.log_vars is not None:
                precision = torch.exp(-self.log_vars[task])
                total_loss = total_loss + precision * loss + self.log_vars[task]
            else:
                total_loss = total_loss + loss

        return total_loss, task_losses
