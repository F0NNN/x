"""DuckDB-based batch feature store for static and aggregate features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


class BatchFeatureStore:
    """Stores static user/item features and pre-computed embeddings in DuckDB.

    Tables:
      - user_features(user_id, age_bucket, gender, locale)
      - item_features(item_id, category, language, author_id, age_hours,
                      likes_count_log, reply_rate, share_rate)
      - embeddings(item_id, emb_type, embedding BLOB)
    """

    def __init__(self, db_path: str = "data/features.duckdb"):
        try:
            import duckdb
            self.conn = duckdb.connect(db_path)
            self._init_tables()
            logger.info("duckdb.connected", path=db_path)
        except Exception as e:
            logger.warning("duckdb.unavailable", error=str(e))
            self.conn = None

    def _init_tables(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS user_features (
                user_id INTEGER PRIMARY KEY,
                age_bucket INTEGER DEFAULT 0,
                gender INTEGER DEFAULT 0,
                locale INTEGER DEFAULT 0
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS item_features (
                item_id INTEGER PRIMARY KEY,
                category INTEGER DEFAULT 0,
                language INTEGER DEFAULT 0,
                author_id INTEGER DEFAULT 0,
                age_hours FLOAT DEFAULT 0.0,
                likes_count_log FLOAT DEFAULT 0.0,
                reply_rate FLOAT DEFAULT 0.0,
                share_rate FLOAT DEFAULT 0.0
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                item_id INTEGER,
                emb_type VARCHAR,
                embedding BLOB,
                PRIMARY KEY (item_id, emb_type)
            )
        """)

    def get_user(self, user_id: int) -> dict[str, Any]:
        if self.conn is None:
            return {"user_id": user_id, "age_bucket": 0, "gender": 0, "locale": 0}

        result = self.conn.execute(
            "SELECT * FROM user_features WHERE user_id = ?", [user_id]
        ).fetchone()

        if result is None:
            return {"user_id": user_id, "age_bucket": 0, "gender": 0, "locale": 0}

        cols = ["user_id", "age_bucket", "gender", "locale"]
        return dict(zip(cols, result))

    def get_item(self, item_id: int) -> dict[str, Any]:
        if self.conn is None:
            return {"item_id": item_id, "category": 0, "language": 0, "author_id": 0,
                    "age_hours": 0.0, "likes_count_log": 0.0, "reply_rate": 0.0, "share_rate": 0.0}

        result = self.conn.execute(
            "SELECT * FROM item_features WHERE item_id = ?", [item_id]
        ).fetchone()

        if result is None:
            return {"item_id": item_id, "category": 0, "language": 0, "author_id": 0,
                    "age_hours": 0.0, "likes_count_log": 0.0, "reply_rate": 0.0, "share_rate": 0.0}

        cols = ["item_id", "category", "language", "author_id",
                "age_hours", "likes_count_log", "reply_rate", "share_rate"]
        return dict(zip(cols, result))

    def get_embedding(self, item_id: int, emb_type: str = "text") -> Optional[np.ndarray]:
        if self.conn is None:
            return None

        result = self.conn.execute(
            "SELECT embedding FROM embeddings WHERE item_id = ? AND emb_type = ?",
            [item_id, emb_type],
        ).fetchone()

        if result is None:
            return None
        return np.frombuffer(result[0], dtype=np.float32)

    def close(self) -> None:
        if self.conn:
            self.conn.close()
