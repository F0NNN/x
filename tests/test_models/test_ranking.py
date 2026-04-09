"""Tests for the candidate-isolated transformer ranking model."""

import torch
import pytest


def make_ranking_config():
    return {
        "ranking": {
            "transformer": {
                "num_layers": 2,
                "hidden_dim": 64,
                "num_heads": 4,
                "dropout": 0.0,
                "max_candidates": 10,
            },
            "task_weights": {
                "click": 1.0,
                "like": 3.0,
                "reply": 5.0,
                "share": 5.0,
                "follow": 8.0,
                "negative": -10.0,
                "dwell_time": 0.5,
                "scroll_depth": 0.3,
            },
            "training": {
                "batch_size": 4,
                "lr": 5e-4,
                "weight_decay": 1e-4,
                "epochs": 1,
                "warmup_steps": 10,
            },
        }
    }


def make_user_features(B=2):
    return {
        "user_id": torch.randint(0, 1000, (B,)),
        "age_bucket": torch.randint(0, 10, (B,)),
        "gender": torch.randint(0, 3, (B,)),
        "locale": torch.randint(0, 50, (B,)),
        "history_ids": torch.randint(0, 1000, (B, 10)),
        "history_len": torch.randint(1, 11, (B,)),
    }


def make_candidate_features(B=2, K=3):
    return [
        {
            "item_id": torch.randint(0, 5000, (B,)),
            "category": torch.randint(0, 100, (B,)),
            "language": torch.randint(0, 50, (B,)),
            "numerical": torch.randn(B, 4),
        }
        for _ in range(K)
    ]


def test_isolated_transformer_forward():
    from src.models.ranking.isolated_transformer import IsolatedTransformerRanker

    config = make_ranking_config()
    model = IsolatedTransformerRanker(config)

    B, K = 2, 3
    user_feat = make_user_features(B)
    cand_feat = make_candidate_features(B, K)

    result = model(user_feat, cand_feat)

    assert result["scores"].shape == (B, K)
    assert "predictions" in result
    assert "click" in result["predictions"]
    assert result["predictions"]["click"].shape == (B, K)


def test_candidate_isolation():
    """Verify that each candidate's score is independent of other candidates."""
    from src.models.ranking.isolated_transformer import IsolatedTransformerRanker

    config = make_ranking_config()
    model = IsolatedTransformerRanker(config)
    model.eval()

    B = 1
    user_feat = make_user_features(B)

    # Score candidate A with candidates [A, B]
    cand_a = make_candidate_features(B, 1)[0]
    cand_b = make_candidate_features(B, 1)[0]

    with torch.no_grad():
        result_ab = model(user_feat, [cand_a, cand_b])
        score_a_with_b = result_ab["scores"][0, 0].item()

        # Score candidate A with candidates [A, C] (different companion)
        cand_c = make_candidate_features(B, 1)[0]
        result_ac = model(user_feat, [cand_a, cand_c])
        score_a_with_c = result_ac["scores"][0, 0].item()

    # Candidate A's score should be the same regardless of companion
    assert abs(score_a_with_b - score_a_with_c) < 1e-4, (
        f"Score changed: {score_a_with_b} vs {score_a_with_c} — isolation violated"
    )


def test_attention_mask():
    from src.models.ranking.attention import build_isolated_attention_mask

    mask = build_isolated_attention_mask(
        num_user_tokens=5, num_candidates=3, tokens_per_candidate=4,
        device=torch.device("cpu"),
    )

    T = 5 + 3 * 4  # 17
    assert mask.shape == (T, T)

    # User tokens attend to each other
    assert (mask[:5, :5] == 0).all()

    # Candidate 1 attends to user
    assert (mask[5:9, :5] == 0).all()

    # Candidate 1 attends to itself
    assert (mask[5:9, 5:9] == 0).all()

    # Candidate 1 does NOT attend to candidate 2
    assert (mask[5:9, 9:13] == float("-inf")).all()


def test_ranking_with_loss():
    from src.models.ranking.isolated_transformer import IsolatedTransformerRanker

    config = make_ranking_config()
    model = IsolatedTransformerRanker(config)

    B, K = 2, 3
    user_feat = make_user_features(B)
    cand_feat = make_candidate_features(B, K)
    labels = {
        "click": torch.randint(0, 2, (B, K)).float(),
        "like": torch.randint(0, 2, (B, K)).float(),
        "dwell_time": torch.rand(B, K) * 10,
    }

    result = model.forward_with_loss(user_feat, cand_feat, labels)

    assert "loss" in result
    assert result["loss"].item() > 0
    result["loss"].backward()
