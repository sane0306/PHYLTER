"""Reproducibility controls; model and split seeds remain independent."""
from __future__ import annotations

import random

import numpy as np
import torch


def set_model_seed(seed: int) -> None:
    """Match the Notebook random-state setup before each model construction."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_random_state(split_seed: int | None) -> int | None:
    """Return the independent future CV split seed without touching model RNG state."""
    return None if split_seed is None else int(split_seed)
