"""Configuration loading with paths resolved relative to the project root."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into a copied configuration mapping."""
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML, resolving an optional ``base_config`` relative to project root."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    base = config.pop("base_config", None)
    if base is None:
        return config
    return deep_update(load_config(base), config)


def project_path(path: str | Path) -> Path:
    """Resolve a project-relative path without changing its meaning when absolute."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
