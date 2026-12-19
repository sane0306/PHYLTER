"""Morphology state remapping and tensor construction exactly used by PHYLTER."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch

from .utils import parse_state_set


def remap_columns_to_dense_int(
    morphology: pd.DataFrame, *, compact_parentheses: bool = True,
) -> tuple[pd.DataFrame, list[int], list[dict[int, int]], list[dict[int, int]]]:
    columns, cardinals, forward_maps, reverse_maps = [], [], [], []
    for column in morphology.columns:
        atoms: set[int] = set()
        for value in morphology[column].values:
            states = parse_state_set(value, compact_parentheses=compact_parentheses)
            if states is not None:
                atoms |= states
        ordered = sorted(atoms)
        if not ordered:
            columns.append(pd.Series(np.nan, index=morphology.index, name=column))
            cardinals.append(0); forward_maps.append({}); reverse_maps.append({})
            continue
        forward = {old: index for index, old in enumerate(ordered)}
        reverse = {index: old for old, index in forward.items()}
        representative = [np.nan if (states := parse_state_set(value, compact_parentheses=compact_parentheses)) is None else float(forward[min(states)]) for value in morphology[column].values]
        columns.append(pd.Series(representative, index=morphology.index, name=column, dtype="float64"))
        cardinals.append(len(ordered)); forward_maps.append(forward); reverse_maps.append(reverse)
    return pd.concat(columns, axis=1), cardinals, forward_maps, reverse_maps


def tensors_for_training_from_S(
    morphology: pd.DataFrame, forward_maps: list[dict[int, int]], device: Optional[torch.device] = None,
    *, compact_parentheses: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_taxa, n_traits = morphology.shape
    hard = np.full((n_taxa, n_traits), -1, dtype=np.int64)
    mask = np.zeros((n_taxa, n_traits), dtype=bool)
    soft_targets: list[torch.Tensor] = []
    for trait_index, column in enumerate(morphology.columns):
        mapping, cardinality = forward_maps[trait_index], len(forward_maps[trait_index])
        target = torch.zeros((n_taxa, cardinality), dtype=torch.float32, device=device)
        for taxon_index, value in enumerate(morphology[column].values):
            states = parse_state_set(value, compact_parentheses=compact_parentheses)
            if states is None or cardinality == 0:
                continue
            mask[taxon_index, trait_index] = True
            codes = [mapping[state] for state in states if state in mapping]
            if not codes:
                continue
            for code in codes:
                target[taxon_index, code] = 1.0 / len(codes)
            hard[taxon_index, trait_index] = min(codes)
        soft_targets.append(target)
    return torch.tensor(hard, dtype=torch.long, device=device), torch.tensor(mask, dtype=torch.bool, device=device), soft_targets
