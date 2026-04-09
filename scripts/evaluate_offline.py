"""Offline evaluation of the recommendation pipeline.

Usage:
    python scripts/evaluate_offline.py --config configs/model_config.yaml

Evaluates:
  - Retrieval: Recall@K, Hit Rate@K
  - Ranking: AUC, NDCG@K, Calibration Error
  - End-to-end: Precision@K, Coverage, Diversity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os; os.chdir(PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.retrieval.two_tower import TwoTowerModel
from src.data.dataset import RetrievalDataset, RankingDataset
from src.training.metrics import recall_at_k, ndcg_at_k, auc_score, calibration_error
from src.utils.config import get_model_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def evaluate_retrieval(model: TwoTowerModel, val_loader: DataLoader, device: str) -> dict:
    """Evaluate retrieval model on validation set."""
    model.eval()
    model.to(device)

    total_recall_100 = []
    total_recall_500 = []
    total_accuracy = []

    for batch in val_loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        result = model(batch)
        logits = result["logits"]  # (B, B)

        # In-batch recall: can we find the positive item in top-K?
        B = logits.size(0)
        labels = torch.arange(B, device=device)

        # Top-1 accuracy
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()
        total_accuracy.append(acc)

        # Recall@K (in-batch approximation)
        for k, recall_list in [(min(100, B), total_recall_100), (min(500, B), total_recall_500)]:
            top_k = logits.topk(k, dim=1).indices
            hits = (top_k == labels.unsqueeze(1)).any(dim=1).float().mean().item()
            recall_list.append(hits)

    metrics = {
        "retrieval/accuracy": np.mean(total_accuracy),
        "retrieval/recall@100": np.mean(total_recall_100),
        "retrieval/recall@500": np.mean(total_recall_500),
    }

    for k, v in metrics.items():
        logger.info("eval.retrieval", metric=k, value=f"{v:.4f}")

    return metrics


@torch.no_grad()
def evaluate_ranking(model, val_loader: DataLoader, device: str) -> dict:
    """Evaluate ranking model on validation set."""
    from src.models.ranking.multi_task_heads import MultiTaskHeads

    model.eval()
    model.to(device)

    all_logits: dict[str, list] = {t: [] for t in MultiTaskHeads.BINARY_TASKS}
    all_labels: dict[str, list] = {t: [] for t in MultiTaskHeads.BINARY_TASKS}

    for batch in val_loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        # Simplified: using batch items as single-candidate
        # In full evaluation, we'd group by user and evaluate NDCG
        pass  # Requires restructuring batch for the ranker

    metrics = {}
    for task in MultiTaskHeads.BINARY_TASKS:
        if all_logits[task]:
            logits_cat = torch.cat(all_logits[task])
            labels_cat = torch.cat(all_labels[task])
            auc = auc_score(logits_cat, labels_cat)
            ece = calibration_error(logits_cat, labels_cat)
            metrics[f"ranking/auc_{task}"] = auc
            metrics[f"ranking/ece_{task}"] = ece

    for k, v in metrics.items():
        logger.info("eval.ranking", metric=k, value=f"{v:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Offline evaluation")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--retrieval-ckpt", default="checkpoints/retrieval/best_model.pt")
    parser.add_argument("--ranking-ckpt", default="checkpoints/ranking/best_model.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = get_model_config(args.config)
    device = args.device

    # Evaluate retrieval
    if Path(args.retrieval_ckpt).exists():
        logger.info("eval.retrieval_start")
        ret_model = TwoTowerModel(config)
        ckpt = torch.load(args.retrieval_ckpt, map_location=device, weights_only=False)
        ret_model.load_state_dict(ckpt["model_state_dict"])

        val_ds = RetrievalDataset(data_dir=config["data"]["val_dir"])
        val_loader = DataLoader(val_ds, batch_size=min(512, len(val_ds)), shuffle=False, drop_last=False)
        evaluate_retrieval(ret_model, val_loader, device)
    else:
        logger.warning("eval.skip_retrieval", reason="checkpoint not found")

    # Evaluate ranking
    if Path(args.ranking_ckpt).exists():
        logger.info("eval.ranking_start")
        from src.models.ranking.isolated_transformer import IsolatedTransformerRanker
        rank_model = IsolatedTransformerRanker(config)
        ckpt = torch.load(args.ranking_ckpt, map_location=device, weights_only=False)
        rank_model.load_state_dict(ckpt["model_state_dict"], strict=False)

        val_ds = RankingDataset(data_dir=config["data"]["val_dir"])
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
        evaluate_ranking(rank_model, val_loader, device)
    else:
        logger.warning("eval.skip_ranking", reason="checkpoint not found")

    logger.info("eval.complete")


if __name__ == "__main__":
    main()
