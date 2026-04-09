"""Recommendation pipeline orchestrator.

Coordinates the full recommendation flow:
  1. Feature fetch
  2. Retrieval (User Tower + FAISS ANN)
  3. Ranking (Isolated Transformer)
  4. Re-ranking (diversity)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.utils.config import get_model_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RecommendationOrchestrator:
    """End-to-end recommendation pipeline.

    Loads retrieval + ranking models directly from training checkpoints.
    """

    def __init__(self):
        self.retrieval = None
        self.ranker = None
        self.ann_index = None
        self.config = None
        self.device = "cpu"

    @classmethod
    def from_config(cls, config_path: str) -> "RecommendationOrchestrator":
        """Build orchestrator from model config file."""
        self = cls()
        self.config = get_model_config(config_path)
        self.device = "cpu"

        # --- Load Retrieval Model ---
        ret_ckpt_path = "checkpoints/retrieval/best_model.pt"
        index_path = "models/retrieval/faiss.index"

        if Path(ret_ckpt_path).exists() and Path(index_path).exists():
            try:
                from src.models.retrieval.two_tower import TwoTowerModel
                from src.models.retrieval.ann_index import ANNIndex

                ckpt = torch.load(ret_ckpt_path, map_location=self.device, weights_only=False)
                self.retrieval = TwoTowerModel(self.config)
                self.retrieval.load_state_dict(ckpt["model_state_dict"])
                self.retrieval.eval()

                self.ann_index = ANNIndex(dim=self.config["retrieval"]["embedding_dim"])
                self.ann_index.load(index_path)

                logger.info("orchestrator.retrieval_loaded")
            except Exception as e:
                logger.error("orchestrator.retrieval_failed", error=str(e))
        else:
            logger.warning("orchestrator.retrieval_not_found",
                           checkpoint=ret_ckpt_path, index=index_path)

        # --- Load Ranking Model ---
        rank_ckpt_path = "checkpoints/ranking/best_model.pt"

        if Path(rank_ckpt_path).exists():
            try:
                from src.models.ranking.isolated_transformer import IsolatedTransformerRanker

                ckpt = torch.load(rank_ckpt_path, map_location=self.device, weights_only=False)
                self.ranker = IsolatedTransformerRanker(self.config)
                self.ranker.load_state_dict(ckpt["model_state_dict"], strict=False)
                self.ranker.eval()

                logger.info("orchestrator.ranker_loaded")
            except Exception as e:
                logger.error("orchestrator.ranker_failed", error=str(e))
        else:
            logger.warning("orchestrator.ranker_not_found", checkpoint=rank_ckpt_path)

        # --- Load item data for enrichment ---
        try:
            import polars as pl
            data_dir = self.config["data"]["train_dir"]
            items_path = Path(data_dir) / "items.parquet"
            if items_path.exists():
                df = pl.read_parquet(items_path)
                self._items = {
                    row["item_id"]: row
                    for row in df.iter_rows(named=True)
                }
                logger.info("orchestrator.items_loaded", count=len(self._items))
            else:
                self._items = {}
        except Exception:
            self._items = {}

        # --- Load user history ---
        try:
            import polars as pl
            data_dir = self.config["data"]["train_dir"]
            interactions_path = Path(data_dir) / "interactions.parquet"
            if interactions_path.exists():
                df = pl.read_parquet(interactions_path).sort("timestamp", descending=True)
                self._user_history = {}
                max_seq = self.config["data"]["max_seq_len"]
                for row in df.group_by("user_id").agg(pl.col("item_id")).iter_rows(named=True):
                    self._user_history[row["user_id"]] = row["item_id"][:max_seq]
            else:
                self._user_history = {}
        except Exception:
            self._user_history = {}

        # --- Load user profiles ---
        try:
            import polars as pl
            data_dir = self.config["data"]["train_dir"]
            users_path = Path(data_dir) / "users.parquet"
            if users_path.exists():
                df = pl.read_parquet(users_path)
                self._users = {
                    row["user_id"]: row
                    for row in df.iter_rows(named=True)
                }
            else:
                self._users = {}
        except Exception:
            self._users = {}

        logger.info("orchestrator.ready",
                     retrieval=self.retrieval is not None,
                     ranker=self.ranker is not None)
        return self

    @torch.no_grad()
    def recommend(
        self,
        user_id: int,
        num_results: int = 10,
        exclude_ids: Optional[set[int]] = None,
    ) -> list[dict]:
        exclude_ids = exclude_ids or set()
        max_seq = self.config["data"]["max_seq_len"]

        # --- Build user features ---
        profile = self._users.get(user_id, {"age_bucket": 0, "gender": 0, "locale": 0})
        history = self._user_history.get(user_id, [])
        padded = (history + [0] * max_seq)[:max_seq]

        user_batch = {
            "user_id": torch.tensor([user_id]),
            "age_bucket": torch.tensor([profile.get("age_bucket", 0)]),
            "gender": torch.tensor([profile.get("gender", 0)]),
            "locale": torch.tensor([profile.get("locale", 0)]),
            "history_ids": torch.tensor([padded]),
            "history_len": torch.tensor([min(len(history), max_seq)]),
        }

        # --- Step 1: Retrieval ---
        if self.retrieval is None or self.ann_index is None:
            return []

        user_emb = self.retrieval.encode_user(user_batch)
        user_np = user_emb.numpy().astype(np.float32)

        retrieval_k = min(num_results * 5, 100)
        scores, ids = self.ann_index.search(user_np, top_k=retrieval_k)

        history_set = set(history) | exclude_ids
        candidates = []
        for score, item_id in zip(scores[0], ids[0]):
            if item_id < 0 or int(item_id) in history_set:
                continue
            candidates.append({"item_id": int(item_id), "score": float(score), "source": "retrieval"})

        if not candidates:
            return []

        # --- Step 2: Ranking ---
        if self.ranker is not None:
            rank_k = min(num_results * 2, len(candidates))
            cand_features = []
            for c in candidates[:rank_k]:
                info = self._items.get(c["item_id"], {})
                cand_features.append({
                    "item_id": torch.tensor([c["item_id"]]),
                    "category": torch.tensor([info.get("category", 0)]),
                    "language": torch.tensor([info.get("language", 0)]),
                    "numerical": torch.tensor([[
                        info.get("likes_count_log", 0.0),
                        info.get("reply_rate", 0.0),
                        info.get("share_rate", 0.0),
                        info.get("age_hours", 0.0),
                    ]]),
                })

            result = self.ranker(user_batch, cand_features)
            rank_scores = result["scores"][0].tolist()
            preds = result["predictions"]

            ranked = []
            for i, c in enumerate(candidates[:rank_k]):
                ranked.append({
                    "item_id": c["item_id"],
                    "score": round(rank_scores[i], 4),
                    "source": c["source"],
                    "p_click": round(torch.sigmoid(preds["click"][0, i]).item(), 4),
                    "p_like": round(torch.sigmoid(preds["like"][0, i]).item(), 4),
                    "category": self._items.get(c["item_id"], {}).get("category", 0),
                })
            ranked.sort(key=lambda x: x["score"], reverse=True)
            return ranked[:num_results]

        # No ranker: return retrieval results
        return candidates[:num_results]

    def close(self) -> None:
        pass
