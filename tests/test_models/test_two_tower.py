"""Tests for the two-tower retrieval model."""

import torch
import pytest


def make_config():
    return {
        "retrieval": {
            "embedding_dim": 64,
            "user_tower": {
                "num_users": 100,
                "num_age_buckets": 5,
                "num_genders": 3,
                "num_locales": 10,
                "transformer_layers": 1,
                "transformer_heads": 2,
                "transformer_dim": 64,
            },
            "item_tower": {
                "num_items": 200,
                "text_input_dim": 32,
                "image_input_dim": 32,
                "num_categories": 10,
                "num_languages": 5,
                "use_multimodal": True,
            },
            "training": {
                "temperature": 0.05,
                "batch_size": 16,
                "lr": 1e-3,
                "weight_decay": 1e-5,
                "epochs": 1,
                "warmup_steps": 10,
            },
        }
    }


def make_batch(B=8, seq_len=10):
    return {
        "user_id": torch.randint(0, 100, (B,)),
        "item_id": torch.randint(0, 200, (B,)),
        "age_bucket": torch.randint(0, 5, (B,)),
        "gender": torch.randint(0, 3, (B,)),
        "locale": torch.randint(0, 10, (B,)),
        "history_ids": torch.randint(0, 200, (B, seq_len)),
        "history_len": torch.randint(1, seq_len + 1, (B,)),
        "category": torch.randint(0, 10, (B,)),
        "language": torch.randint(0, 5, (B,)),
        "text_emb": torch.randn(B, 32),
        "image_emb": torch.randn(B, 32),
    }


def test_two_tower_forward():
    from src.models.retrieval.two_tower import TwoTowerModel

    config = make_config()
    model = TwoTowerModel(config)
    batch = make_batch()

    result = model(batch)

    assert "loss" in result
    assert "user_emb" in result
    assert "item_emb" in result
    assert result["user_emb"].shape == (8, 64)
    assert result["item_emb"].shape == (8, 64)
    assert result["loss"].item() > 0


def test_embeddings_normalized():
    from src.models.retrieval.two_tower import TwoTowerModel

    model = TwoTowerModel(make_config())
    batch = make_batch()
    result = model(batch)

    norms = torch.norm(result["user_emb"], dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    norms = torch.norm(result["item_emb"], dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_gradient_flow():
    from src.models.retrieval.two_tower import TwoTowerModel

    model = TwoTowerModel(make_config())
    batch = make_batch()
    result = model(batch)
    result["loss"].backward()

    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad, "No gradients flowed through the model"
