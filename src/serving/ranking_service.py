"""Ranking service: scores candidates using the Isolated Transformer.

Supports both PyTorch and ONNX Runtime backends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.utils.logging import get_logger
from src.utils.monitoring import RANKING_LATENCY

logger = get_logger(__name__)


class RankingService:
    """Scores candidate items for a user using the ranking model."""

    def __init__(
        self,
        model_path: str,
        config: dict,
        backend: str = "onnx",  # "onnx" or "pytorch"
        device: str = "cpu",
    ):
        self.device = device
        self.backend = backend
        self.max_batch = config.get("pipeline", {}).get("max_ranking_batch", 50)
        self.task_weights = config.get("ranking", {}).get("task_weights", {
            "click": 1.0, "like": 3.0, "reply": 5.0, "share": 5.0,
            "follow": 8.0, "negative": -10.0, "dwell_time": 0.5, "scroll_depth": 0.3,
        })

        if backend == "onnx" and Path(model_path).suffix == ".onnx":
            self._load_onnx(model_path)
        else:
            self._load_pytorch(model_path, config)

        logger.info("ranking_service.loaded", backend=backend)

    def _load_onnx(self, model_path: str) -> None:
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.onnx_mode = True

    def _load_pytorch(self, model_path: str, config: dict) -> None:
        from src.models.ranking.isolated_transformer import IsolatedTransformerRanker

        self.model = IsolatedTransformerRanker(config)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model.to(self.device)
        self.onnx_mode = False

    @torch.no_grad()
    def rank(
        self,
        user_features: dict[str, int | list[int]],
        candidates: list[dict],
    ) -> list[dict]:
        """Score and rank candidate items.

        Args:
            user_features: user feature dict
            candidates: list of {"item_id": int, "score": float, ...} from retrieval

        Returns:
            Same list re-sorted by ranking score, with "score" updated
        """
        if not candidates:
            return []

        with RANKING_LATENCY.time():
            if self.onnx_mode:
                scores = self._rank_onnx(user_features, candidates)
            else:
                scores = self._rank_pytorch(user_features, candidates)

        # Update scores and sort
        for cand, score in zip(candidates, scores):
            cand["score"] = float(score)

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates

    def _rank_pytorch(
        self, user_features: dict, candidates: list[dict]
    ) -> list[float]:
        """Score using PyTorch model (for development / GPU serving)."""
        B = 1  # single user
        device = self.device

        # Build user feature tensors
        uf = {}
        for key in ("user_id", "age_bucket", "gender", "locale", "history_len"):
            uf[key] = torch.tensor([user_features.get(key, 0)], dtype=torch.long, device=device)

        history = user_features.get("history_ids", [])
        if len(history) < 50:
            history = history + [0] * (50 - len(history))
        uf["history_ids"] = torch.tensor([history[:50]], dtype=torch.long, device=device)

        # Process candidates in batches
        all_scores = []
        for i in range(0, len(candidates), self.max_batch):
            chunk = candidates[i : i + self.max_batch]
            cand_features = []
            for c in chunk:
                cf = {
                    "item_id": torch.tensor([c.get("item_id", 0)], dtype=torch.long, device=device),
                    "category": torch.tensor([c.get("category", 0)], dtype=torch.long, device=device),
                    "language": torch.tensor([c.get("language", 0)], dtype=torch.long, device=device),
                }
                if "numerical" in c:
                    cf["numerical"] = torch.tensor([c["numerical"]], dtype=torch.float32, device=device)
                cand_features.append(cf)

            result = self.model(uf, cand_features)
            chunk_scores = result["scores"][0].cpu().tolist()  # (K,)
            all_scores.extend(chunk_scores)

        return all_scores

    def _rank_onnx(
        self, user_features: dict, candidates: list[dict]
    ) -> list[float]:
        """Score using ONNX Runtime (for production CPU/GPU serving)."""
        # Simplified: ONNX export would flatten the model inputs
        # For now, fall back to a simulated scoring
        logger.warning("onnx.not_fully_implemented", msg="Using retrieval scores as fallback")
        return [c.get("score", 0.0) for c in candidates]
