"""Exploration strategies to balance exploitation and discovery.

Three mechanisms:
1. Thompson Sampling: sample from posterior for each item's engagement rate
2. Ranking Perturbation: randomly boost low-ranked candidates
3. Exploration Slots: reserve positions for new/cold-start content

This is a key improvement over X/Phoenix which has no explicit exploration.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ExplorationStrategy:
    """Manages exploration/exploitation tradeoffs in the recommendation pipeline."""

    def __init__(self, config: dict):
        self.use_thompson = config.get("thompson_sampling", True)
        self.perturbation_eps = config.get("perturbation_epsilon", 0.05)
        self.exploration_ratio = config.get("exploration_slots_ratio", 0.1)

        # Thompson Sampling state: Beta distribution params per item
        # In production, these would be in Redis; here we use a dict for simplicity
        self._item_alpha: dict[int, float] = {}  # successes + prior
        self._item_beta: dict[int, float] = {}   # failures + prior

        # Pool of items eligible for exploration (new/cold-start)
        self._exploration_pool: list[int] = []

    def thompson_sample_score(self, item_id: int, base_score: float) -> float:
        """Adjust score using Thompson Sampling.

        Samples from Beta(alpha, beta) posterior for the item's engagement rate,
        then blends with the model's base score.
        """
        if not self.use_thompson:
            return base_score

        alpha = self._item_alpha.get(item_id, 1.0)
        beta = self._item_beta.get(item_id, 1.0)

        # Sample from posterior
        sampled_rate = np.random.beta(alpha, beta)

        # Blend: 80% model score + 20% Thompson sample
        return 0.8 * base_score + 0.2 * sampled_rate

    def update_thompson(self, item_id: int, engaged: bool) -> None:
        """Update Beta distribution params after observing engagement."""
        if engaged:
            self._item_alpha[item_id] = self._item_alpha.get(item_id, 1.0) + 1
        else:
            self._item_beta[item_id] = self._item_beta.get(item_id, 1.0) + 1

    def apply_perturbation(self, candidates: list[dict]) -> list[dict]:
        """Randomly boost some lower-ranked candidates.

        With probability epsilon, swap a random candidate into a higher position.
        """
        if not candidates or self.perturbation_eps <= 0:
            return candidates

        result = list(candidates)
        n = len(result)

        for i in range(min(10, n)):  # only perturb top-10 positions
            if random.random() < self.perturbation_eps:
                # Swap with a random candidate from the bottom half
                j = random.randint(n // 2, n - 1)
                result[i], result[j] = result[j], result[i]

        return result

    def get_exploration_candidates(self, num_candidates: int = 50) -> list[dict]:
        """Get candidates from the exploration pool.

        In production, this would fetch recently published items
        and items with few impressions from a separate index.
        """
        if not self._exploration_pool:
            return []

        sample_size = min(num_candidates, len(self._exploration_pool))
        sampled = random.sample(self._exploration_pool, sample_size)

        return [
            {"item_id": item_id, "score": 0.0, "source": "explore"}
            for item_id in sampled
        ]

    def set_exploration_pool(self, item_ids: list[int]) -> None:
        """Update the exploration pool (called periodically)."""
        self._exploration_pool = item_ids
        logger.info("exploration.pool_updated", size=len(item_ids))

    def insert_exploration_slots(
        self, ranked_items: list[dict], total_slots: int
    ) -> list[dict]:
        """Insert exploration items into reserved positions.

        Reserves `exploration_ratio` of positions for exploration content.
        """
        num_explore = max(1, int(total_slots * self.exploration_ratio))
        explore_items = self.get_exploration_candidates(num_explore)

        if not explore_items:
            return ranked_items

        # Insert exploration items at evenly spaced positions
        result = list(ranked_items)
        interval = max(1, total_slots // (num_explore + 1))

        for i, item in enumerate(explore_items):
            pos = min((i + 1) * interval, len(result))
            result.insert(pos, item)

        return result[:total_slots]
