"""Retrieval service: encodes user and searches ANN index."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from src.models.towers.user_tower import UserTower
from src.models.retrieval.ann_index import ANNIndex
from src.utils.logging import get_logger
from src.utils.monitoring import RETRIEVAL_LATENCY

logger = get_logger(__name__)


class RetrievalService:
    """Encodes user features and performs ANN search for candidate retrieval."""

    def __init__(
        self,
        user_tower_path: str,
        index_path: str,
        config: dict,
        device: str = "cpu",
    ):
        self.device = device
        self.top_k = config.get("pipeline", {}).get("retrieval_top_k", 500)

        # Load user tower model
        checkpoint = torch.load(user_tower_path, map_location=device, weights_only=False)
        self.user_tower = UserTower(
            num_users=config.get("num_users", 1_000_000),
            num_items=config.get("num_items", 5_000_000),
            embedding_dim=config.get("embedding_dim", 128),
        )
        # Load state dict from either full model or user tower checkpoint
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        # Filter for user_tower keys if from full TwoTowerModel
        tower_keys = {k.replace("user_tower.", ""): v for k, v in state_dict.items()
                      if k.startswith("user_tower.")}
        if tower_keys:
            self.user_tower.load_state_dict(tower_keys)
        else:
            self.user_tower.load_state_dict(state_dict)

        self.user_tower.eval()
        self.user_tower.to(device)

        # Load FAISS index
        self.ann_index = ANNIndex(dim=config.get("embedding_dim", 128))
        self.ann_index.load(index_path)

        logger.info("retrieval_service.loaded")

    @torch.no_grad()
    def retrieve(
        self,
        user_features: dict[str, int | list[int]],
        exclude_ids: Optional[set[int]] = None,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """Retrieve top-K candidate items for a user.

        Args:
            user_features: dict with user_id, age_bucket, gender, locale, history_ids, history_len
            exclude_ids: item IDs to exclude from results
            top_k: override default top_k

        Returns:
            List of {"item_id": int, "score": float, "source": "retrieval"}
        """
        k = top_k or self.top_k

        with RETRIEVAL_LATENCY.time():
            # Prepare tensors (batch size = 1)
            batch = {}
            for key in ("user_id", "age_bucket", "gender", "locale", "history_len"):
                val = user_features.get(key, 0)
                batch[key] = torch.tensor([val], dtype=torch.long, device=self.device)

            history = user_features.get("history_ids", [])
            if len(history) < 50:
                history = history + [0] * (50 - len(history))
            batch["history_ids"] = torch.tensor([history[:50]], dtype=torch.long, device=self.device)

            # Encode user
            user_emb = self.user_tower(**batch)  # (1, D)
            user_emb_np = user_emb.cpu().numpy().astype(np.float32)

            # ANN search
            oversample = 2 if exclude_ids else 1
            scores, ids = self.ann_index.search(user_emb_np, k * oversample)

        # Filter and format results
        results = []
        for score, item_id in zip(scores[0], ids[0]):
            if item_id < 0:
                continue
            item_id = int(item_id)
            if exclude_ids and item_id in exclude_ids:
                continue
            results.append({
                "item_id": item_id,
                "score": float(score),
                "source": "retrieval",
            })
            if len(results) >= k:
                break

        return results
