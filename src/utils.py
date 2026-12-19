"""Small shared helpers kept behaviorally compatible with the source Notebook."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj):
    """
    Convert common NumPy objects to standard Python objects so that
    json.dump() can serialize CV folds, metrics, and configuration values.

    This keeps normal Python objects unchanged and only handles objects
    that the standard JSON encoder cannot serialize directly.
    """
    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    raise TypeError(
        f"Object of type {obj.__class__.__name__} "
        "is not JSON serializable"
    )


def save_json(path: str | Path, obj: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            obj,
            handle,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )


def load_json(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def norm_name(value: str) -> str:
    value = str(value).strip()
    value = re.sub(r"\s+", "_", value)
    value = value.replace("-", "_").lower()
    value = re.sub(r"[^a-z0-9_]", "", value)
    return re.sub(r"_+", "_", value)


def parse_state_set(value: object, *, compact_parentheses: bool = True) -> Optional[set[int]]:
    """Parse categorical states, including compact ``{01}`` and ``(13)`` notation."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    text = str(value).strip()

    if text == "" or text in ["?", "-", "nan", "NaN"]:
        return None

    if compact_parentheses and re.fullmatch(r"\d+\.0+", text):
        return {int(text.split(".", 1)[0])}

    is_braced = text.startswith("{") and text.endswith("}")
    is_parenthesized = compact_parentheses and text.startswith("(") and text.endswith(")")
    if is_braced or is_parenthesized:
        inside = text[1:-1].strip()

        if inside == "":
            return None

        if re.search(r"[,\s/;]", inside):
            values = re.findall(r"\d+", inside)
            return set(map(int, values)) if values else None

        if all(character.isdigit() for character in inside):
            return {int(character) for character in inside}

        values = re.findall(r"\d+", inside)
        return set(map(int, values)) if values else None

    if re.fullmatch(r"\d+", text):
        return {int(text)}

    values = re.findall(r"\d+", text)
    return set(map(int, values)) if values else None