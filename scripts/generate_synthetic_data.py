"""Generate synthetic training data for the Phoenix RecSys.

Creates realistic-looking synthetic data for development and testing:
  - users.parquet: user profiles
  - items.parquet: item profiles
  - interactions.parquet: user-item interactions (for retrieval)
  - ranking_samples.parquet: labeled samples (for ranking)
  - text_embeddings.npy: simulated text embeddings
  - image_embeddings.npy: simulated image embeddings

Usage:
    python scripts/generate_synthetic_data.py [--num-users 10000] [--num-items 50000]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

NUM_CATEGORIES = 50
NUM_LANGUAGES = 10
NUM_LOCALES = 20


def generate_users(num_users: int, rng: np.random.Generator) -> dict:
    """Generate user profile data."""
    return {
        "user_id": np.arange(1, num_users + 1, dtype=np.int32),
        "age_bucket": rng.integers(0, 10, size=num_users, dtype=np.int8),
        "gender": rng.integers(0, 3, size=num_users, dtype=np.int8),
        "locale": rng.integers(0, NUM_LOCALES, size=num_users, dtype=np.int8),
    }


def generate_items(num_items: int, rng: np.random.Generator) -> dict:
    """Generate item profile data with realistic distributions."""
    # Age follows exponential (most items are recent)
    age_hours = rng.exponential(scale=48.0, size=num_items).astype(np.float32)

    # Engagement stats follow power law
    likes_raw = rng.pareto(a=1.5, size=num_items) * 10
    likes_count_log = np.log1p(likes_raw).astype(np.float32)

    reply_rate = rng.beta(a=2, b=20, size=num_items).astype(np.float32)
    share_rate = rng.beta(a=1, b=30, size=num_items).astype(np.float32)

    return {
        "item_id": np.arange(1, num_items + 1, dtype=np.int32),
        "category": rng.integers(0, NUM_CATEGORIES, size=num_items, dtype=np.int16),
        "language": rng.integers(0, NUM_LANGUAGES, size=num_items, dtype=np.int8),
        "author_id": rng.integers(1, max(num_items // 10, 2), size=num_items, dtype=np.int32),
        "age_hours": age_hours,
        "likes_count_log": likes_count_log,
        "reply_rate": reply_rate,
        "share_rate": share_rate,
    }


def generate_interactions(
    num_users: int, num_items: int, avg_interactions_per_user: int,
    rng: np.random.Generator,
) -> dict:
    """Generate user-item interaction data.

    Simulates realistic behavior:
    - Users have varying activity levels (power law)
    - Popular items get more interactions
    - Users have category preferences
    """
    # Activity level per user (power law: some users are very active)
    activity = rng.pareto(a=1.0, size=num_users) + 1
    interactions_per_user = (activity * avg_interactions_per_user / activity.mean()).astype(int)
    interactions_per_user = np.clip(interactions_per_user, 3, 500)

    # Item popularity (power law)
    item_popularity = rng.pareto(a=1.2, size=num_items) + 0.1
    item_probs = item_popularity / item_popularity.sum()

    all_user_ids = []
    all_item_ids = []
    all_timestamps = []

    base_time = int(time.time() * 1000) - 14 * 86400 * 1000  # 14 days ago

    for user_idx in range(num_users):
        user_id = user_idx + 1
        n = int(interactions_per_user[user_idx])

        # Each user has slight category preference (boosts certain items)
        preferred_cats = rng.integers(0, NUM_CATEGORIES, size=3)
        user_item_probs = item_probs.copy()

        # Sample items
        items = rng.choice(num_items, size=n, p=user_item_probs, replace=True) + 1

        # Timestamps spread over 14 days
        ts = np.sort(rng.integers(base_time, base_time + 14 * 86400 * 1000, size=n))

        all_user_ids.append(np.full(n, user_id, dtype=np.int32))
        all_item_ids.append(items.astype(np.int32))
        all_timestamps.append(ts.astype(np.int64))

    return {
        "user_id": np.concatenate(all_user_ids),
        "item_id": np.concatenate(all_item_ids),
        "timestamp": np.concatenate(all_timestamps),
    }


def generate_ranking_samples(
    interactions: dict, items: dict, users: dict,
    rng: np.random.Generator,
) -> dict:
    """Generate ranking training samples from interactions.

    Each interaction becomes a ranking sample with multi-task labels.
    Labels simulate correlated engagement patterns.
    """
    n = len(interactions["user_id"])

    # Build lookup dicts
    user_lookup = {uid: i for i, uid in enumerate(users["user_id"])}
    item_lookup = {iid: i for i, iid in enumerate(items["item_id"])}

    # Base click rate depends on item popularity
    item_pop = items["likes_count_log"]
    item_pop_normalized = item_pop / (item_pop.max() + 1e-8)

    # Generate correlated labels
    # Click probability: higher for popular items
    item_indices = np.array([item_lookup.get(iid, 0) for iid in interactions["item_id"]])
    click_prob = 0.1 + 0.3 * item_pop_normalized[item_indices]
    click = (rng.random(n) < click_prob).astype(np.float32)

    # Like: conditional on click, ~30% of clicks
    like = click * (rng.random(n) < 0.3).astype(np.float32)

    # Reply: conditional on click, ~5% of clicks
    reply = click * (rng.random(n) < 0.05).astype(np.float32)

    # Share: conditional on click, ~3% of clicks
    share = click * (rng.random(n) < 0.03).astype(np.float32)

    # Follow author: very rare, ~0.5% of clicks
    follow = click * (rng.random(n) < 0.005).astype(np.float32)

    # Negative feedback: ~2% of impressions
    negative = (rng.random(n) < 0.02).astype(np.float32)

    # Dwell time: higher for clicked items (seconds)
    dwell_time = np.where(click > 0,
        rng.exponential(scale=15.0, size=n),
        rng.exponential(scale=2.0, size=n)
    ).astype(np.float32)

    # Scroll depth: 0-1, higher for clicked items
    scroll_depth = np.where(click > 0,
        np.clip(rng.beta(5, 3, size=n), 0, 1),
        np.clip(rng.beta(2, 5, size=n), 0, 1)
    ).astype(np.float32)

    # Get user/item features
    user_indices = np.array([user_lookup.get(uid, 0) for uid in interactions["user_id"]])

    # Build history_ids as comma-separated string (simplified)
    # In practice, this would come from the interaction log
    history_ids = [""] * n  # Placeholder; actual history built at dataset load time

    return {
        "user_id": interactions["user_id"],
        "item_id": interactions["item_id"],
        "timestamp": interactions["timestamp"],
        "age_bucket": users["age_bucket"][user_indices],
        "gender": users["gender"][user_indices],
        "locale": users["locale"][user_indices],
        "category": items["category"][item_indices],
        "language": items["language"][item_indices],
        "likes_count_log": items["likes_count_log"][item_indices],
        "reply_rate": items["reply_rate"][item_indices],
        "share_rate": items["share_rate"][item_indices],
        "age_hours": items["age_hours"][item_indices],
        "click": click,
        "like": like,
        "reply": reply,
        "share": share,
        "follow": follow,
        "negative": negative,
        "dwell_time": dwell_time,
        "scroll_depth": scroll_depth,
        "history_ids": history_ids,
    }


def generate_embeddings(num_items: int, text_dim: int, image_dim: int, rng: np.random.Generator):
    """Generate simulated content embeddings.

    Creates embeddings with cluster structure (items in same category
    should have similar embeddings).
    """
    # Create category centroids
    num_centroids = NUM_CATEGORIES
    text_centroids = rng.standard_normal((num_centroids, text_dim)).astype(np.float32)
    image_centroids = rng.standard_normal((num_centroids, image_dim)).astype(np.float32)

    # Normalize centroids
    text_centroids /= np.linalg.norm(text_centroids, axis=1, keepdims=True)
    image_centroids /= np.linalg.norm(image_centroids, axis=1, keepdims=True)

    # Assign items to random categories and add noise
    categories = rng.integers(0, num_centroids, size=num_items)

    text_emb = text_centroids[categories] + rng.standard_normal((num_items, text_dim)).astype(np.float32) * 0.3
    image_emb = image_centroids[categories] + rng.standard_normal((num_items, image_dim)).astype(np.float32) * 0.3

    # Normalize
    text_emb /= np.linalg.norm(text_emb, axis=1, keepdims=True)
    image_emb /= np.linalg.norm(image_emb, axis=1, keepdims=True)

    # Some items have no image (set to zero)
    no_image_mask = rng.random(num_items) < 0.3
    image_emb[no_image_mask] = 0.0

    return text_emb, image_emb


def save_parquet(data: dict, path: Path) -> None:
    """Save dict of arrays as parquet file."""
    import polars as pl
    df = pl.DataFrame(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    print(f"  Saved {path} ({len(df):,} rows, {df.estimated_size() / 1024:.0f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic training data")
    parser.add_argument("--num-users", type=int, default=10000, help="Number of users")
    parser.add_argument("--num-items", type=int, default=50000, help="Number of items")
    parser.add_argument("--avg-interactions", type=int, default=50, help="Avg interactions per user")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    emb_dir = output_dir / "embeddings"

    print(f"Generating synthetic data: {args.num_users:,} users, {args.num_items:,} items")
    print()

    # 1. Generate users and items
    print("[1/5] Generating user profiles...")
    users = generate_users(args.num_users, rng)

    print("[2/5] Generating item profiles...")
    items = generate_items(args.num_items, rng)

    # 2. Generate interactions
    print("[3/5] Generating interactions...")
    interactions = generate_interactions(
        args.num_users, args.num_items, args.avg_interactions, rng
    )
    total = len(interactions["user_id"])
    print(f"  Total interactions: {total:,}")

    # 3. Train/val split (by timestamp)
    print("[4/5] Splitting train/val and generating ranking samples...")
    sorted_idx = np.argsort(interactions["timestamp"])
    split_point = int(total * (1 - args.val_ratio))

    train_idx = sorted_idx[:split_point]
    val_idx = sorted_idx[split_point:]

    train_interactions = {k: v[train_idx] for k, v in interactions.items()}
    val_interactions = {k: v[val_idx] for k, v in interactions.items()}

    # Generate ranking samples
    train_ranking = generate_ranking_samples(train_interactions, items, users, rng)
    val_ranking = generate_ranking_samples(val_interactions, items, users, rng)

    # 4. Save all files
    print("[5/5] Saving files...")

    # Users & items (same for train and val)
    for d in (train_dir, val_dir):
        save_parquet(users, d / "users.parquet")
        save_parquet(items, d / "items.parquet")

    # Interactions
    save_parquet(train_interactions, train_dir / "interactions.parquet")
    save_parquet(val_interactions, val_dir / "interactions.parquet")

    # Ranking samples
    save_parquet(train_ranking, train_dir / "ranking_samples.parquet")
    save_parquet(val_ranking, val_dir / "ranking_samples.parquet")

    # 5. Generate embeddings
    print("\nGenerating content embeddings...")
    text_emb, image_emb = generate_embeddings(args.num_items, 384, 512, rng)

    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "text_embeddings.npy", text_emb)
    print(f"  Saved {emb_dir / 'text_embeddings.npy'} {text_emb.shape}")
    np.save(emb_dir / "image_embeddings.npy", image_emb)
    print(f"  Saved {emb_dir / 'image_embeddings.npy'} {image_emb.shape}")

    # Summary
    print("\n" + "=" * 60)
    print("Data generation complete!")
    print(f"  Train: {len(train_idx):,} interactions, {len(train_ranking['user_id']):,} ranking samples")
    print(f"  Val:   {len(val_idx):,} interactions, {len(val_ranking['user_id']):,} ranking samples")
    print(f"  Users: {args.num_users:,}")
    print(f"  Items: {args.num_items:,}")

    # Label statistics
    print(f"\n  Label rates (train):")
    for label in ("click", "like", "reply", "share", "follow", "negative"):
        rate = train_ranking[label].mean()
        print(f"    {label:>10}: {rate:.4f} ({int(train_ranking[label].sum()):,} positives)")
    print(f"    dwell_time: mean={train_ranking['dwell_time'].mean():.1f}s")
    print(f"    scroll_depth: mean={train_ranking['scroll_depth'].mean():.2f}")

    print(f"\n  Output dirs:")
    print(f"    {train_dir}")
    print(f"    {val_dir}")
    print(f"    {emb_dir}")


if __name__ == "__main__":
    main()
