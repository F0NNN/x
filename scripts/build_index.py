"""Build FAISS ANN index from trained item tower embeddings.

Usage:
    python scripts/build_index.py --config configs/model_config.yaml

Steps:
  1. Load trained TwoTowerModel checkpoint
  2. Encode all items through the item tower
  3. Build FAISS IVF-PQ index
  4. Save index to models/retrieval/faiss.index
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os; os.chdir(PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.retrieval.two_tower import TwoTowerModel
from src.models.retrieval.ann_index import ANNIndex
from src.utils.config import get_model_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_item_data(data_dir: str) -> dict[str, np.ndarray]:
    """Load item features for encoding."""
    import polars as pl

    items_df = pl.read_parquet(Path(data_dir) / "items.parquet")
    return {
        "item_id": items_df["item_id"].to_numpy(),
        "category": items_df["category"].to_numpy(),
        "language": items_df["language"].to_numpy(),
    }


@torch.no_grad()
def encode_all_items(
    model: TwoTowerModel,
    item_data: dict[str, np.ndarray],
    text_emb_path: str | None = None,
    image_emb_path: str | None = None,
    batch_size: int = 1024,
    device: str = "cpu",
) -> np.ndarray:
    """Encode all items through the item tower.

    Returns:
        (N, D) float32 array of item embeddings
    """
    model.eval()
    N = len(item_data["item_id"])

    # Load pre-computed content embeddings
    text_emb = None
    image_emb = None
    if text_emb_path and Path(text_emb_path).exists():
        text_emb = np.load(text_emb_path, mmap_mode="r")
    if image_emb_path and Path(image_emb_path).exists():
        image_emb = np.load(image_emb_path, mmap_mode="r")

    all_embeddings = []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = {
            "item_id": torch.tensor(item_data["item_id"][start:end], dtype=torch.long, device=device),
            "category": torch.tensor(item_data["category"][start:end], dtype=torch.long, device=device),
            "language": torch.tensor(item_data["language"][start:end], dtype=torch.long, device=device),
        }

        if text_emb is not None:
            batch["text_emb"] = torch.tensor(
                text_emb[start:end].copy(), dtype=torch.float32, device=device
            )
        if image_emb is not None:
            batch["image_emb"] = torch.tensor(
                image_emb[start:end].copy(), dtype=torch.float32, device=device
            )

        emb = model.encode_item(batch)  # (B, D)
        all_embeddings.append(emb.cpu().numpy())

        if (start // batch_size) % 100 == 0:
            logger.info("encode.progress", items=end, total=N)

    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index")
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/retrieval/best_model.pt")
    parser.add_argument("--output", default="models/retrieval/faiss.index")
    parser.add_argument("--text-emb", default="data/embeddings/text_embeddings.npy")
    parser.add_argument("--image-emb", default="data/embeddings/image_embeddings.npy")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = get_model_config(args.config)
    device = args.device

    # Load model
    logger.info("loading.model", checkpoint=args.checkpoint)
    model = TwoTowerModel(config)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # Load item data
    item_data = load_item_data(config["data"]["train_dir"])
    logger.info("loaded.items", count=len(item_data["item_id"]))

    # Encode all items
    embeddings = encode_all_items(
        model, item_data,
        text_emb_path=args.text_emb,
        image_emb_path=args.image_emb,
        device=device,
    )
    logger.info("encoded.items", shape=embeddings.shape)

    # Build index
    ann_cfg = config["ann_index"]
    index = ANNIndex(
        dim=config["retrieval"]["embedding_dim"],
        index_type=ann_cfg["type"],
        nlist=ann_cfg["nlist"],
        m=ann_cfg["m"],
        nprobe=ann_cfg["nprobe"],
    )
    index.build(embeddings, ids=item_data["item_id"])

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(output_path)

    logger.info("index.complete", output=args.output, num_items=len(embeddings))


if __name__ == "__main__":
    main()
