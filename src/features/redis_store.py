"""Redis-based realtime feature store."""

from __future__ import annotations

import json
from typing import Any, Optional

from src.utils.logging import get_logger

logger = get_logger(__name__)


class RedisFeatureStore:
    """Stores and retrieves realtime user features from Redis.

    Features stored as JSON hash fields with TTL for auto-expiry.
    Also handles Transformer KV-cache and ranking score cache.
    """

    def __init__(self, url: str = "redis://localhost:6379", default_ttl: int = 3600):
        try:
            import redis
            self.client = redis.from_url(url, decode_responses=True)
            self.client.ping()
            logger.info("redis.connected", url=url)
        except Exception as e:
            logger.warning("redis.unavailable", error=str(e))
            self.client = None
        self.default_ttl = default_ttl

    def get_user_realtime(self, user_id: int) -> dict[str, Any]:
        """Get realtime features for a user."""
        if self.client is None:
            return self._defaults()

        key = f"user:rt:{user_id}"
        data = self.client.hgetall(key)
        if not data:
            return self._defaults()

        return {
            "clicks_1h": int(data.get("clicks_1h", 0)),
            "likes_1h": int(data.get("likes_1h", 0)),
            "impressions_1h": int(data.get("impressions_1h", 0)),
            "active_minutes_1h": float(data.get("active_minutes_1h", 0.0)),
        }

    def set_user_realtime(self, user_id: int, features: dict[str, float]) -> None:
        """Update realtime features with TTL."""
        if self.client is None:
            return

        key = f"user:rt:{user_id}"
        self.client.hset(key, mapping={k: str(v) for k, v in features.items()})
        self.client.expire(key, self.default_ttl)

    def get_kv_cache(self, user_id: int) -> Optional[bytes]:
        """Get cached Transformer KV-cache for user context."""
        if self.client is None:
            return None
        key = f"kv:{user_id}"
        return self.client.get(key)

    def set_kv_cache(self, user_id: int, data: bytes, ttl: int = 300) -> None:
        """Cache Transformer KV-cache."""
        if self.client is None:
            return
        key = f"kv:{user_id}"
        self.client.set(key, data, ex=ttl)

    def get_score_cache(self, user_id: int, item_id: int) -> Optional[float]:
        """Get cached ranking score."""
        if self.client is None:
            return None
        key = f"score:{user_id}:{item_id}"
        val = self.client.get(key)
        return float(val) if val else None

    def set_score_cache(
        self, user_id: int, item_id: int, score: float, ttl: int = 60
    ) -> None:
        """Cache ranking score."""
        if self.client is None:
            return
        key = f"score:{user_id}:{item_id}"
        self.client.set(key, str(score), ex=ttl)

    def close(self) -> None:
        if self.client:
            self.client.close()

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {
            "clicks_1h": 0,
            "likes_1h": 0,
            "impressions_1h": 0,
            "active_minutes_1h": 0.0,
        }
