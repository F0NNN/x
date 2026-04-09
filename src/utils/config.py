"""Configuration loader."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def get_model_config(path: str | Path = "configs/model_config.yaml") -> dict[str, Any]:
    return load_config(path)


def get_serving_config(path: str | Path = "configs/serving_config.yaml") -> dict[str, Any]:
    return load_config(path)


def get_feature_config(path: str | Path = "configs/feature_config.yaml") -> dict[str, Any]:
    return load_config(path)
