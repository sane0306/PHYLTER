"""Deterministic, family-grouped and clade-balanced CV fold construction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import ensure_dir, load_json, save_json


@dataclass(frozen=True)
class FoldAssignment:
    """One fixed family-level partition of taxa, serializable without RNG state."""

    n_splits: int
    seed: int
    fold_by_taxon: tuple[int, ...]

    def fold_indices(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(self.fold_by_taxon, dtype=int)
        test = np.flatnonzero(values == fold)
        train = np.flatnonzero(values != fold)
        return train, test

    def to_dict(self) -> dict:
        return {"n_splits": self.n_splits, "seed": self.seed, "fold_by_taxon": list(self.fold_by_taxon)}

    @classmethod
    def from_dict(cls, data: dict) -> "FoldAssignment":
        return cls(int(data["n_splits"]), int(data["seed"]), tuple(map(int, data["fold_by_taxon"])))

# family folds
class BalancedFamilyGroupKFold:
    """Assign whole families greedily while balancing taxon and observed-clade counts.

    This is deliberately not a taxon-level random split. The splitter shuffles only
    equal-priority family tie breaks with ``seed`` and never separates a family.
    """

    def __init__(self, n_splits: int, seed: int, taxon_weight: float = 1.0, clade_weight: float = 1.0) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits, self.seed = int(n_splits), int(seed)
        self.taxon_weight, self.clade_weight = float(taxon_weight), float(clade_weight)

    def assign(self, family_labels: Iterable[object], clade_labels: Iterable[object]) -> FoldAssignment:
        family = pd.Series(list(family_labels), dtype="object").fillna("unknown").astype(str)
        clade = pd.Series(list(clade_labels), dtype="object").fillna("unknown").astype(str)
        if len(family) != len(clade):
            raise ValueError("family_labels and clade_labels must have the same length.")
        families = sorted(family.unique().tolist())
        if len(families) < self.n_splits:
            raise ValueError(f"Need at least {self.n_splits} families, found {len(families)}.")
        clades = sorted(clade.unique().tolist())
        table = pd.crosstab(family, clade).reindex(index=families, columns=clades, fill_value=0).astype(float)
        sizes = table.sum(axis=1)
        rng = np.random.default_rng(self.seed)
        tie_order = {name: value for name, value in zip(families, rng.permutation(len(families)))}
        ordered = sorted(families, key=lambda name: (-sizes[name], -int((table.loc[name] > 0).sum()), tie_order[name]))
        target_taxa = float(len(family)) / self.n_splits
        target_clades = table.sum(axis=0).to_numpy(dtype=float) / self.n_splits
        fold_taxa = np.zeros(self.n_splits, dtype=float)
        fold_clades = np.zeros((self.n_splits, len(clades)), dtype=float)
        family_to_fold: dict[str, int] = {}
        for position, name in enumerate(ordered):
            profile = table.loc[name].to_numpy(dtype=float)
            candidate_folds = [position] if position < self.n_splits else list(range(self.n_splits))
            scores: list[tuple[float, float, int]] = []
            for fold in candidate_folds:
                new_taxa = fold_taxa.copy(); new_clades = fold_clades.copy()
                new_taxa[fold] += sizes[name]; new_clades[fold] += profile
                taxa_error = np.mean(((new_taxa - target_taxa) / max(target_taxa, 1.0)) ** 2)
                clade_error = np.mean(((new_clades - target_clades) / np.maximum(target_clades, 1.0)) ** 2)
                scores.append((self.taxon_weight * taxa_error + self.clade_weight * clade_error, fold_taxa[fold], fold))
            _, _, selected = min(scores)
            family_to_fold[name] = selected
            fold_taxa[selected] += sizes[name]
            fold_clades[selected] += profile
        return FoldAssignment(self.n_splits, self.seed, tuple(family_to_fold[name] for name in family))


def build_outer_and_inner_folds(
    family_labels: Iterable[object], clade_labels: Iterable[object], outer_splits: int, inner_splits: int, split_seed: int
) -> tuple[FoldAssignment, dict[int, FoldAssignment]]:
    """Create outer folds and inner folds only within each corresponding outer train set."""
    family, clade = list(family_labels), list(clade_labels)
    outer = BalancedFamilyGroupKFold(outer_splits, split_seed).assign(family, clade)
    inner: dict[int, FoldAssignment] = {}
    for outer_fold in range(outer_splits):
        train_indices, _ = outer.fold_indices(outer_fold)
        local = BalancedFamilyGroupKFold(inner_splits, split_seed + 10_000 + outer_fold).assign(
            [family[i] for i in train_indices], [clade[i] for i in train_indices]
        )
        fold_by_taxon = np.full(len(family), -1, dtype=int)
        fold_by_taxon[train_indices] = np.asarray(local.fold_by_taxon, dtype=int)
        inner[outer_fold] = FoldAssignment(local.n_splits, local.seed, tuple(fold_by_taxon))
    return outer, inner


def assignment_table(assignment: FoldAssignment, taxon_names: Iterable[str], family_labels: Iterable[object], clade_labels: Iterable[object]) -> pd.DataFrame:
    """Taxon-level auditable assignment table."""
    return pd.DataFrame({"taxon_index": range(len(assignment.fold_by_taxon)), "taxon": list(taxon_names), "family": list(family_labels), "clade": list(clade_labels), "fold": assignment.fold_by_taxon})


def fold_balance_table(assignment: FoldAssignment, family_labels: Iterable[object], clade_labels: Iterable[object]) -> pd.DataFrame:
    frame = pd.DataFrame({"family": list(family_labels), "clade": list(clade_labels), "fold": assignment.fold_by_taxon})
    rows = []
    for fold in range(assignment.n_splits):
        subset = frame.loc[frame["fold"] == fold]
        rows.append({"fold": fold, "n_taxa": len(subset), "n_families": subset["family"].nunique(), **{f"clade__{name}": count for name, count in subset["clade"].value_counts().items()}})
    return pd.DataFrame(rows).fillna(0).sort_values("fold")


def save_fold_plan(path: str | Path, outer: FoldAssignment, inner: dict[int, FoldAssignment], taxon_names, family_labels, clade_labels) -> None:
    """Save machine-readable plan plus taxon and balance audit CSVs exactly once."""
    path = Path(path); ensure_dir(path)
    save_json(path / "fold_assignments.json", {"outer": outer.to_dict(), "inner": {str(key): value.to_dict() for key, value in inner.items()}})
    assignment_table(outer, taxon_names, family_labels, clade_labels).to_csv(path / "outer_taxon_assignments.csv", index=False)
    fold_balance_table(outer, family_labels, clade_labels).to_csv(path / "outer_fold_balance.csv", index=False)
    for fold, assignment in inner.items():
        train_mask = np.asarray(assignment.fold_by_taxon) >= 0
        assignment_table(assignment, taxon_names, family_labels, clade_labels).loc[train_mask].to_csv(path / f"inner_outer{fold}_taxon_assignments.csv", index=False)
        fold_balance_table(assignment, family_labels, clade_labels).to_csv(path / f"inner_outer{fold}_fold_balance.csv", index=False)


def load_fold_plan(path: str | Path, taxon_names: Iterable[str] | None = None) -> tuple[FoldAssignment, dict[int, FoldAssignment]]:
    """Load fixed fold indices and optionally check the exact prepared taxon order."""
    path = Path(path)
    data = load_json(path / "fold_assignments.json")
    outer = FoldAssignment.from_dict(data["outer"])
    inner = {int(key): FoldAssignment.from_dict(value) for key, value in data["inner"].items()}
    if taxon_names is not None:
        audit = pd.read_csv(path / "outer_taxon_assignments.csv").sort_values("taxon_index")
        if audit["taxon"].astype(str).tolist() != list(map(str, taxon_names)) or audit["fold"].astype(int).tolist() != list(outer.fold_by_taxon):
            raise ValueError(f"Fold plan at {path} does not match the prepared taxon order. Use the correct fold directory or generate a new plan.")
    return outer, inner
