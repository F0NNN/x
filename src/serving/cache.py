"""Three-layer caching for the recommendation pipeline.

L1: Item embedding cache (FAISS index itself - managed by ANNIndex)
L2: User context KV-cache (Transformer intermediate states, stored in Redis)
L3: Item score cache (ranking scores per user-item pair, stored in Redis)

The candidate-isolated attention design makes L2 and L3 particularly effective:
- L2: User context KV doesn't depend on candidates, so it's reusable across all candidates
- L3: Each item's score is independent of other candidates in the batch
"""

from __future__ import annotations

from typing import Optional

from src.features.redis_store import RedisFeatureStore
from src.utils.logging import get_logger
from src.utils.monitoring import CACHE_HITS

logger = get_logger(__name__)


class CacheManager:
    """Manages all caching layers for the recommendation pipeline."""

    def __init__(self, redis_url: str, config: dict):
        self.redis = RedisFeatureStore(
            url=redis_url,
            default_ttl=config.get("redis", {}).get("feature_ttl", 3600),
        )
        self.kv_ttl = config.get("redis", {}).get("kv_cache_ttl", 300)
        self.score_ttl = config.get("redis", {}).get("score_cache_ttl", 60)

    def get_kv_cache(self, user_id: int) -> Optional[bytes]:
        """Get cached Transformer KV states for user context."""
        result = self.redis.get_kv_cache(user_id)
        if result is not None:
            CACHE_HITS.labels(cache_layer="kv").inc()
        return result

    def set_kv_cache(self, user_id: int, data: bytes) -> None:
        """Cache Transformer KV states."""
        self.redis.set_kv_cache(user_id, data, ttl=self.kv_ttl)

    def get_cached_scores(
        self, user_id: int, item_ids: list[int]
    ) -> dict[int, float]:
        """Get cached ranking scores for user-item pairs.

        Returns:
            Dict of item_id -> cached score (only for cache hits)
        """
        cached = {}
        for item_id in item_ids:
            score = self.redis.get_score_cache(user_id, item_id)
            if score is not None:
                cached[item_id] = score
                CACHE_HITS.labels(cache_layer="score").inc()
        return cached

    def set_scores(self, user_id: int, scores: dict[int, float]) -> None:
        """Cache ranking scores for user-item pairs."""
        for item_id, score in scores.items():
            self.redis.set_score_cache(user_id, item_id, score, ttl=self.score_ttl)

    def close(self) -> None:
        self.redis.close()
