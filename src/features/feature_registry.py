"""Feature registry: metadata about all features used in the system."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import yaml


class FeatureType(str, Enum):
    CATEGORICAL = "categorical"
    NUMERICAL = "numerical"
    EMBEDDING = "embedding"


class FeatureSource(str, Enum):
    BATCH = "batch"
    REDIS = "redis"


@dataclass
class FeatureSpec:
    name: str
    type: FeatureType
    source: FeatureSource
    dim: Optional[int] = None  # for embedding type


class FeatureRegistry:
    """Central registry of all feature definitions.

    Loaded from configs/feature_config.yaml.
    """

    def __init__(self, config_path: str = "configs/feature_config.yaml"):
        with open(config_path) as f:
            config = yaml.safe_load(f)

        self.user_features: list[FeatureSpec] = []
        self.item_features: list[FeatureSpec] = []

        for section in ("static", "realtime"):
            for feat in config.get("user_features", {}).get(section, []):
                self.user_features.append(FeatureSpec(
                    name=feat["name"],
                    type=FeatureType(feat["type"]),
                    source=FeatureSource(feat["source"]),
                    dim=feat.get("dim"),
                ))

        for section in ("static", "aggregate"):
            for feat in config.get("item_features", {}).get(section, []):
                self.item_features.append(FeatureSpec(
                    name=feat["name"],
                    type=FeatureType(feat["type"]),
                    source=FeatureSource(feat["source"]),
                    dim=feat.get("dim"),
                ))

    def get_user_feature(self, name: str) -> Optional[FeatureSpec]:
        return next((f for f in self.user_features if f.name == name), None)

    def get_item_feature(self, name: str) -> Optional[FeatureSpec]:
        return next((f for f in self.item_features if f.name == name), None)
