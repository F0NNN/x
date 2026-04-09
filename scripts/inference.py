"""Run inference for a given user.

Usage:
    python scripts/inference.py --user-id 42
    python scripts/inference.py --user-id 42 --top-k 10
    python scripts/inference.py --user-id 42 --config configs/model_config_small.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os
os.chdir(PROJECT_ROOT)

import numpy as np
import torch

from src.models.retrieval.two_tower import TwoTowerModel
from src.models.retrieval.ann_index import ANNIndex
from src.models.ranking.isolated_transformer import IsolatedTransformerRanker
from src.utils.config import get_model_config


class RecommendationEngine:
    """Loads all models and runs the full recommendation pipeline."""

    def __init__(self, config_path: str = "configs/model_config_small.yaml"):
        self.config = get_model_config(config_path)
        self.device = "cpu"

        print("Loading models...")

        # Retrieval
        ret_ckpt = torch.load(
            "checkpoints/retrieval/best_model.pt",
            map_location=self.device, weights_only=False,
        )
        self.ret_model = TwoTowerModel(self.config)
        self.ret_model.load_state_dict(ret_ckpt["model_state_dict"])
        self.ret_model.eval()

        # FAISS index
        self.ann = ANNIndex(dim=self.config["retrieval"]["embedding_dim"])
        self.ann.load("models/retrieval/faiss.index")

        # Ranking
        rank_ckpt = torch.load(
            "checkpoints/ranking/best_model.pt",
            map_location=self.device, weights_only=False,
        )
        self.rank_model = IsolatedTransformerRanker(self.config)
        self.rank_model.load_state_dict(rank_ckpt["model_state_dict"], strict=False)
        self.rank_model.eval()

        # Load user/item data for display
        try:
            import polars as pl
            data_dir = self.config["data"]["train_dir"]
            self.users = pl.read_parquet(f"{data_dir}/users.parquet")
            self.items = pl.read_parquet(f"{data_dir}/items.parquet")
            self.interactions = pl.read_parquet(f"{data_dir}/interactions.parquet")
        except Exception:
            self.users = self.items = self.interactions = None

        print("Models loaded.\n")

    def get_user_history(self, user_id: int, max_len: int = 5) -> list[int]:
        """Get user's recent interaction history."""
        if self.interactions is None:
            return []
        user_ints = (
            self.interactions
            .filter(self.interactions["user_id"] == user_id)
            .sort("timestamp", descending=True)
        )
        return user_ints["item_id"].head(max_len).to_list()

    def get_user_profile(self, user_id: int) -> dict:
        """Get user profile features."""
        if self.users is None:
            return {"age_bucket": 0, "gender": 0, "locale": 0}
        row = self.users.filter(self.users["user_id"] == user_id)
        if len(row) == 0:
            return {"age_bucket": 0, "gender": 0, "locale": 0}
        return row.row(0, named=True)

    def get_item_info(self, item_id: int) -> dict:
        """Get item features for display."""
        if self.items is None:
            return {}
        row = self.items.filter(self.items["item_id"] == item_id)
        if len(row) == 0:
            return {}
        return row.row(0, named=True)

    @torch.no_grad()
    def recommend(self, user_id: int, top_k: int = 10, retrieval_k: int = 50) -> dict:
        """Run full recommendation pipeline.

        Returns dict with recommendations, timings, and debug info.
        """
        max_seq = self.config["data"]["max_seq_len"]
        timings = {}

        # --- User features ---
        t0 = time.perf_counter()
        profile = self.get_user_profile(user_id)
        history = self.get_user_history(user_id, max_len=max_seq)
        padded = (history + [0] * max_seq)[:max_seq]

        user_batch = {
            "user_id": torch.tensor([user_id]),
            "age_bucket": torch.tensor([profile.get("age_bucket", 0)]),
            "gender": torch.tensor([profile.get("gender", 0)]),
            "locale": torch.tensor([profile.get("locale", 0)]),
            "history_ids": torch.tensor([padded]),
            "history_len": torch.tensor([len(history)]),
        }
        timings["feature_fetch"] = (time.perf_counter() - t0) * 1000

        # --- Retrieval ---
        t1 = time.perf_counter()
        user_emb = self.ret_model.encode_user(user_batch)
        user_np = user_emb.numpy().astype(np.float32)
        scores, ids = self.ann.search(user_np, top_k=retrieval_k)
        timings["retrieval"] = (time.perf_counter() - t1) * 1000

        # Filter valid candidates (exclude history)
        history_set = set(history)
        candidates_raw = [
            (int(iid), float(s))
            for iid, s in zip(ids[0], scores[0])
            if iid >= 0 and int(iid) not in history_set
        ]

        # --- Ranking ---
        t2 = time.perf_counter()
        rank_candidates = min(top_k * 2, len(candidates_raw))
        cand_list = []
        for item_id, _ in candidates_raw[:rank_candidates]:
            info = self.get_item_info(item_id)
            cand_list.append({
                "item_id": torch.tensor([item_id]),
                "category": torch.tensor([info.get("category", 0)]),
                "language": torch.tensor([info.get("language", 0)]),
                "numerical": torch.tensor([[
                    info.get("likes_count_log", 0.0),
                    info.get("reply_rate", 0.0),
                    info.get("share_rate", 0.0),
                    info.get("age_hours", 0.0),
                ]]),
            })

        result = self.rank_model(user_batch, cand_list)
        timings["ranking"] = (time.perf_counter() - t2) * 1000

        # --- Assemble results ---
        final = []
        rank_scores = result["scores"][0].tolist()
        preds = result["predictions"]

        for i, (item_id, ret_score) in enumerate(candidates_raw[:rank_candidates]):
            info = self.get_item_info(item_id)
            final.append({
                "item_id": item_id,
                "rank_score": rank_scores[i],
                "retrieval_score": ret_score,
                "category": info.get("category", "?"),
                "language": info.get("language", "?"),
                "p_click": torch.sigmoid(preds["click"][0, i]).item(),
                "p_like": torch.sigmoid(preds["like"][0, i]).item(),
                "p_reply": torch.sigmoid(preds["reply"][0, i]).item(),
                "p_share": torch.sigmoid(preds["share"][0, i]).item(),
                "dwell_time": preds["dwell_time"][0, i].item(),
                "scroll_depth": preds["scroll_depth"][0, i].item(),
            })

        final.sort(key=lambda x: x["rank_score"], reverse=True)
        final = final[:top_k]

        timings["total"] = sum(timings.values())

        return {
            "user_id": user_id,
            "profile": profile,
            "history": history,
            "items": final,
            "timings": timings,
            "retrieval_candidates": len(candidates_raw),
            "ranked_candidates": rank_candidates,
        }


def print_results(result: dict) -> None:
    """Pretty-print recommendation results."""
    print("=" * 70)
    print(f"  Recommendations for User {result['user_id']}")
    print("=" * 70)

    p = result["profile"]
    print(f"  Profile:  age_bucket={p.get('age_bucket','?')}  gender={p.get('gender','?')}  locale={p.get('locale','?')}")
    print(f"  History:  {result['history'][:10]}{'...' if len(result['history']) > 10 else ''}")
    print(f"  Pipeline: {result['retrieval_candidates']} retrieved → {result['ranked_candidates']} ranked → {len(result['items'])} returned")
    print()

    # Header
    print(f"  {'Rank':<5}{'Item':<8}{'Score':<9}{'Cat':<5}{'Lang':<5}"
          f"{'P(click)':<10}{'P(like)':<10}{'P(reply)':<10}{'Dwell(s)':<10}{'Scroll':<8}")
    print("  " + "-" * 68)

    for rank, item in enumerate(result["items"], 1):
        print(f"  {rank:<5}{item['item_id']:<8}{item['rank_score']:<9.3f}"
              f"{item['category']:<5}{item['language']:<5}"
              f"{item['p_click']:<10.4f}{item['p_like']:<10.4f}{item['p_reply']:<10.4f}"
              f"{item['dwell_time']:<10.2f}{item['scroll_depth']:<8.2f}")

    print()
    t = result["timings"]
    print(f"  Latency:  feature={t['feature_fetch']:.1f}ms  "
          f"retrieval={t['retrieval']:.1f}ms  "
          f"ranking={t['ranking']:.1f}ms  "
          f"total={t['total']:.1f}ms")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Run recommendation inference")
    parser.add_argument("--user-id", type=int, required=True, help="User ID to recommend for")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results")
    parser.add_argument("--config", default="configs/model_config_small.yaml")
    args = parser.parse_args()

    engine = RecommendationEngine(args.config)
    result = engine.recommend(args.user_id, top_k=args.top_k)
    print_results(result)


if __name__ == "__main__":
    main()
