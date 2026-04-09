"""Unified feature store interface.

Abstracts over Redis (realtime) and DuckDB (batch) feature sources,
providing a single API for the serving layer to fetch features.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.features.redis_store import RedisFeatureStore
from src.features.batch_store import BatchFeatureStore
from src.utils.logging import get_logger

logger = get_logger(__name__)


class FeatureStore:
    """Unified feature retrieval from multiple backends."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        batch_db_path: str = "data/features.duckdb",
    ):
        self.redis = RedisFeatureStore(redis_url)
        self.batch = BatchFeatureStore(batch_db_path)

    def get_user_features(self, user_id: int) -> dict[str, Any]:
        """Fetch all user features (batch + realtime merged)."""
        batch_features = self.batch.get_user(user_id)
        realtime_features = self.redis.get_user_realtime(user_id)
        return {**batch_features, **realtime_features}

    def get_item_features(self, item_id: int) -> dict[str, Any]:
        """Fetch item features from batch store."""
        return self.batch.get_item(item_id)

    def get_item_features_batch(self, item_ids: list[int]) -> list[dict[str, Any]]:
        """Fetch features for multiple items."""
        return [self.batch.get_item(iid) for iid in item_ids]

    def get_item_embedding(self, item_id: int, emb_type: str = "text") -> Optional[np.ndarray]:
        """Fetch pre-computed content embedding for an item."""
        return self.batch.get_embedding(item_id, emb_type)

    def update_user_realtime(self, user_id: int, features: dict[str, float]) -> None:
        """Update realtime user features (called from stream processor)."""
        self.redis.set_user_realtime(user_id, features)

    def close(self) -> None:
        self.redis.close()
        self.batch.close()
