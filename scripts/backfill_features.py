"""Backfill feature store from raw event data.

Usage:
    python scripts/backfill_features.py --data-dir data/train --db data/features.duckdb

Reads raw parquet data and populates:
  - DuckDB: user_features, item_features tables
  - Numpy: text_embeddings.npy, image_embeddings.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os; os.chdir(PROJECT_ROOT)

import polars as pl

from src.utils.logging import get_logger

logger = get_logger(__name__)


def backfill_user_features(data_dir: Path, db_path: str) -> None:
    """Load user profiles into DuckDB."""
    import duckdb

    users_path = data_dir / "users.parquet"
    if not users_path.exists():
        logger.warning("backfill.skip_users", reason="users.parquet not found")
        return

    conn = duckdb.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_features (
            user_id INTEGER PRIMARY KEY,
            age_bucket INTEGER DEFAULT 0,
            gender INTEGER DEFAULT 0,
            locale INTEGER DEFAULT 0
        )
    """)
    conn.execute(f"""
        INSERT OR REPLACE INTO user_features
        SELECT user_id, age_bucket, gender, locale
        FROM read_parquet('{users_path}')
    """)
    count = conn.execute("SELECT COUNT(*) FROM user_features").fetchone()[0]
    conn.close()
    logger.info("backfill.users", count=count)


def backfill_item_features(data_dir: Path, db_path: str) -> None:
    """Load item profiles into DuckDB."""
    import duckdb

    items_path = data_dir / "items.parquet"
    if not items_path.exists():
        logger.warning("backfill.skip_items", reason="items.parquet not found")
        return

    conn = duckdb.connect(db_path)
    conn.execute("""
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
    conn.execute(f"""
        INSERT OR REPLACE INTO item_features
        SELECT item_id, category, language, author_id,
               age_hours, likes_count_log, reply_rate, share_rate
        FROM read_parquet('{items_path}')
    """)
    count = conn.execute("SELECT COUNT(*) FROM item_features").fetchone()[0]
    conn.close()
    logger.info("backfill.items", count=count)


def main():
    parser = argparse.ArgumentParser(description="Backfill feature store")
    parser.add_argument("--data-dir", default="data/train")
    parser.add_argument("--db", default="data/features.duckdb")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    backfill_user_features(data_dir, args.db)
    backfill_item_features(data_dir, args.db)

    logger.info("backfill.complete")


if __name__ == "__main__":
    main()
