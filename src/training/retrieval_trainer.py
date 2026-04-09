"""Trainer for the two-tower retrieval model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.models.retrieval.two_tower import TwoTowerModel
from src.data.dataset import RetrievalDataset
from src.training.trainer import BaseTrainer
from src.training.metrics import recall_at_k
from src.utils.config import get_model_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RetrievalTrainer(BaseTrainer):
    """Trainer specialized for two-tower retrieval model."""

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        result = self.model(batch)
        loss = result["loss"]
        loss.backward()

        # Compute batch recall (diagonal should be highest in each row)
        with torch.no_grad():
            logits = result["logits"]
            preds = logits.argmax(dim=1)
            labels = torch.arange(logits.size(0), device=logits.device)
            accuracy = (preds == labels).float().mean().item()

        return {"loss": loss.item(), "batch_accuracy": accuracy}

    def val_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        result = self.model(batch)
        logits = result["logits"]
        preds = logits.argmax(dim=1)
        labels = torch.arange(logits.size(0), device=logits.device)
        accuracy = (preds == labels).float().mean().item()

        return {"val_loss": result["loss"].item(), "val_accuracy": accuracy}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    args = parser.parse_args()

    config = get_model_config(args.config)
    ret_cfg = config["retrieval"]["training"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device", device=device)

    # Build datasets
    train_ds = RetrievalDataset(
        data_dir=config["data"]["train_dir"],
        max_seq_len=config["data"]["max_seq_len"],
    )
    val_ds = RetrievalDataset(
        data_dir=config["data"]["val_dir"],
        max_seq_len=config["data"]["max_seq_len"],
    )

    use_cuda = device == "cuda"
    num_workers = 4 if use_cuda else 0

    train_loader = DataLoader(
        train_ds, batch_size=ret_cfg["batch_size"], shuffle=True,
        num_workers=num_workers, pin_memory=use_cuda, drop_last=len(train_ds) > ret_cfg["batch_size"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(ret_cfg["batch_size"], len(val_ds)), shuffle=False,
        num_workers=num_workers, pin_memory=use_cuda, drop_last=len(val_ds) > ret_cfg["batch_size"],
    )

    # Build model
    model = TwoTowerModel(config)

    # Train
    trainer = RetrievalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=ret_cfg["lr"],
        weight_decay=ret_cfg["weight_decay"],
        epochs=ret_cfg["epochs"],
        warmup_steps=ret_cfg["warmup_steps"],
        device=device,
        checkpoint_dir="checkpoints/retrieval",
    )

    trainer.train(val_metric_key="val_accuracy")
    logger.info("training.complete")


if __name__ == "__main__":
    main()
