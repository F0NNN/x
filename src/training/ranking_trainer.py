"""Trainer for the Candidate-Isolated Transformer ranking model."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from src.models.ranking.isolated_transformer import IsolatedTransformerRanker
from src.models.ranking.multi_task_heads import MultiTaskHeads
from src.data.dataset import RankingDataset
from src.training.trainer import BaseTrainer
from src.training.losses import MultiTaskLoss
from src.training.metrics import auc_score
from src.utils.config import get_model_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RankingTrainer(BaseTrainer):
    """Trainer specialized for the ranking model."""

    def __init__(self, *args, **kwargs):
        # Build criterion before super().__init__ so its params join the optimizer
        device = kwargs.get("device", "cuda")
        self.criterion = MultiTaskLoss(
            binary_tasks=MultiTaskHeads.BINARY_TASKS,
            regression_tasks=MultiTaskHeads.REGRESSION_TASKS,
            use_uncertainty_weights=True,
        ).to(device)

        # Attach criterion params to model so BaseTrainer picks them up
        model = args[0] if args else kwargs["model"]
        model._criterion = self.criterion

        super().__init__(*args, **kwargs)

    def _prepare_ranking_batch(self, batch: dict[str, torch.Tensor]):
        """Restructure flat batch into user_features + candidate_features format.

        For training, each sample has one candidate (the actual impression).
        """
        user_features = {
            "user_id": batch["user_id"],
            "age_bucket": batch["age_bucket"],
            "gender": batch["gender"],
            "locale": batch["locale"],
            "history_ids": batch["history_ids"],
            "history_len": batch["history_len"],
        }

        # Single candidate per sample during training
        numerical = torch.stack([
            batch["likes_count_log"],
            batch["reply_rate"],
            batch["share_rate"],
            batch["age_hours"],
        ], dim=-1)

        candidate_features = [{
            "item_id": batch["item_id"],
            "category": batch["category"],
            "language": batch["language"],
            "numerical": numerical,
        }]

        labels = {task: batch["labels"][task].unsqueeze(1) for task in batch["labels"]}

        return user_features, candidate_features, labels

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        user_feat, cand_feat, labels = self._prepare_ranking_batch(batch)

        result = self.model.forward_with_loss(user_feat, cand_feat, labels)
        loss = result["loss"]
        loss.backward()

        metrics = {"loss": loss.item()}
        for task, task_loss in result["task_losses"].items():
            metrics[f"loss_{task}"] = task_loss.item()

        return metrics

    def val_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        user_feat, cand_feat, labels = self._prepare_ranking_batch(batch)
        result = self.model.forward_with_loss(user_feat, cand_feat, labels)

        metrics = {"val_loss": result["loss"].item()}

        # Compute AUC for binary tasks
        for task in MultiTaskHeads.BINARY_TASKS:
            if task in labels and task in result["predictions"]:
                auc = auc_score(result["predictions"][task].flatten(), labels[task].flatten())
                metrics[f"val_auc_{task}"] = auc

        return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    args = parser.parse_args()

    config = get_model_config(args.config)
    r_cfg = config["ranking"]["training"]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    max_samples = config["data"].get("max_ranking_samples", 0)
    train_ds = RankingDataset(data_dir=config["data"]["train_dir"], max_seq_len=config["data"]["max_seq_len"], max_samples=max_samples)
    val_ds = RankingDataset(data_dir=config["data"]["val_dir"], max_seq_len=config["data"]["max_seq_len"], max_samples=max(max_samples // 5, 0) if max_samples else 0)

    use_cuda = device == "cuda"
    num_workers = 4 if use_cuda else 0

    train_loader = DataLoader(
        train_ds, batch_size=r_cfg["batch_size"], shuffle=True,
        num_workers=num_workers, pin_memory=use_cuda, drop_last=len(train_ds) > r_cfg["batch_size"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(r_cfg["batch_size"], len(val_ds)), shuffle=False,
        num_workers=num_workers, pin_memory=use_cuda, drop_last=len(val_ds) > r_cfg["batch_size"],
    )

    model = IsolatedTransformerRanker(config)

    trainer = RankingTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=r_cfg["lr"],
        weight_decay=r_cfg["weight_decay"],
        epochs=r_cfg["epochs"],
        warmup_steps=r_cfg["warmup_steps"],
        device=device,
        checkpoint_dir="checkpoints/ranking",
    )

    trainer.train(val_metric_key="val_auc_click")
    logger.info("ranking_training.complete")


if __name__ == "__main__":
    main()
