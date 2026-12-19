"""Distance-calibrated placement of pseudo-fossils on a fixed backbone tree."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from Bio import Phylo
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class LinearCalibration:
    """Zero-intercept conversion from latent to molecular-tree distance."""

    slope: float
    r_squared: float
    n_pairs: int

    def predict(self, latent_distances: np.ndarray) -> np.ndarray:
        return self.slope * np.asarray(latent_distances, dtype=float)


@dataclass(frozen=True)
class Placement:
    """A query attachment point represented by an edge and a coordinate on it."""

    edge_index: int
    position_from_first: float
    terminal_length: float = 0.0
    objective: float = 0.0


def fit_linear_calibration(latents: np.ndarray, tree_distances: np.ndarray) -> LinearCalibration:
    """Fit ``tree distance = slope * latent distance`` using reference pairs only."""
    latent = np.asarray(latents, dtype=float)
    tree = np.asarray(tree_distances, dtype=float)
    if latent.ndim != 2 or tree.shape != (latent.shape[0], latent.shape[0]):
        raise ValueError("Latents and tree distances must describe the same reference taxa.")
    dz = np.linalg.norm(latent[:, None, :] - latent[None, :, :], axis=2)
    upper = np.triu_indices(latent.shape[0], k=1)
    x, y = dz[upper], tree[upper]
    if len(x) == 0 or not np.any(x > 0):
        raise ValueError("Cannot calibrate distances from fewer than two distinct reference latents.")
    slope = max(0.0, float(np.dot(x, y) / np.dot(x, x)))
    fitted = slope * x
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = np.nan if total == 0 else float(1.0 - np.sum((y - fitted) ** 2) / total)
    return LinearCalibration(slope=slope, r_squared=r_squared, n_pairs=len(x))


def scaled_tree(path: str | Path, scale: float):
    """Read a Newick tree and express every branch in PHYLTER's ``T_leaf`` units."""
    tree = Phylo.read(str(path), "newick")
    if scale <= 0:
        raise ValueError("Tree scale must be positive.")
    for clade in tree.find_clades():
        if clade.branch_length is not None:
            clade.branch_length = float(clade.branch_length) / float(scale)
    return tree


def pruned_tree(tree, taxa_to_remove: Iterable[str]):
    """Return a copy of ``tree`` with all query taxa removed from the backbone."""
    result = deepcopy(tree)
    requested = set(map(str, taxa_to_remove))
    terminals = {str(clade.name): clade for clade in result.get_terminals()}
    missing = requested.difference(terminals)
    if missing:
        raise ValueError(f"Cannot prune taxa absent from molecular tree: {sorted(missing)}")
    for name in sorted(requested):
        result.prune(terminals[name])
    return result


class Backbone:
    """Small tree helper for exhaustive least-squares query placement."""

    def __init__(self, tree) -> None:
        self.tree = tree
        self.nodes, self.node_index, self.edges = [], {}, []
        self._walk(tree.root, parent=None)
        self._node_distances = self._all_node_distances()
        self.leaves = {str(node.name): index for index, node in enumerate(self.nodes) if node.is_terminal()}

    def _walk(self, node, parent: int | None) -> int:
        index = len(self.nodes)
        self.nodes.append(node)
        self.node_index[id(node)] = index
        if parent is not None:
            length = float(node.branch_length or 0.0)
            self.edges.append((parent, index, length))
        for child in node.clades:
            self._walk(child, index)
        return index

    def _all_node_distances(self) -> np.ndarray:
        adjacency = [[] for _ in self.nodes]
        for first, second, length in self.edges:
            adjacency[first].append((second, length))
            adjacency[second].append((first, length))
        distances = np.zeros((len(self.nodes), len(self.nodes)), dtype=float)
        for start in range(len(self.nodes)):
            stack, visited = [(start, -1, 0.0)], set()
            while stack:
                node, parent, distance = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                distances[start, node] = distance
                for child, length in adjacency[node]:
                    if child != parent:
                        stack.append((child, node, distance + length))
        return distances

    def diameter(self) -> float:
        indices = np.asarray(list(self.leaves.values()), dtype=int)
        return float(self._node_distances[np.ix_(indices, indices)].max())

    def leaf_distances(self, taxon: str, references: list[str]) -> np.ndarray:
        if taxon not in self.leaves:
            raise KeyError(f"Taxon '{taxon}' is not present in this tree.")
        return np.asarray([self._node_distances[self.leaves[taxon], self.leaves[name]] for name in references], dtype=float)

    def validate_reference_distances(self, references: list[str], expected: np.ndarray, tolerance: float = 1e-5) -> None:
        observed = np.asarray([[self._node_distances[self.leaves[a], self.leaves[b]] for b in references] for a in references])
        if not np.allclose(observed, expected, rtol=tolerance, atol=tolerance):
            largest = float(np.max(np.abs(observed - expected)))
            raise ValueError(f"Backbone branch lengths do not match PHYLTER T_leaf values (maximum difference {largest:g}).")

    def place(self, predicted_distances: np.ndarray, references: list[str], weights: np.ndarray | None = None) -> Placement:
        """Find the non-negative pendant length and point on any edge with minimum SSE."""
        predicted = np.asarray(predicted_distances, dtype=float)
        if predicted.shape != (len(references),):
            raise ValueError("One predicted query-to-reference distance is required per reference taxon.")
        if not np.all(np.isfinite(predicted)):
            raise ValueError("Predicted distances must be finite.")
        weights = np.ones_like(predicted) if weights is None else np.asarray(weights, dtype=float)
        if weights.shape != predicted.shape or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("Placement weights must be non-negative with at least one positive value.")
        leaf_indices = np.asarray([self.leaves[name] for name in references], dtype=int)
        best: Placement | None = None
        for edge_index, (first, second, length) in enumerate(self.edges):
            first_to_leaf = self._node_distances[first, leaf_indices]
            second_to_leaf = self._node_distances[second, leaf_indices]

            def score(position: float) -> tuple[float, float]:
                on_backbone = np.minimum(position + first_to_leaf, (length - position) + second_to_leaf)
                terminal = max(0.0, float(np.sum(weights * (predicted - on_backbone)) / np.sum(weights)))
                return float(np.sum(weights * (predicted - on_backbone - terminal) ** 2)), terminal

            if length <= 1e-12:
                objective, terminal = score(0.0)
                candidate = Placement(edge_index, 0.0, terminal, objective)
            else:
                result = minimize_scalar(lambda point: score(float(point))[0], bounds=(0.0, length), method="bounded")
                position = float(result.x)
                objective, terminal = score(position)
                # Bounded optimisation can miss an endpoint in nearly flat objectives.
                for endpoint in (0.0, length):
                    endpoint_objective, endpoint_terminal = score(endpoint)
                    if endpoint_objective < objective:
                        position, objective, terminal = endpoint, endpoint_objective, endpoint_terminal
                candidate = Placement(edge_index, position, terminal, objective)
            if best is None or candidate.objective < best.objective:
                best = candidate
        if best is None:
            raise ValueError("The backbone contains no branches available for placement.")
        return best

    def point_distance(self, first: Placement, second: Placement) -> float:
        """Patristic distance between two attachment points on this backbone."""
        if first.edge_index == second.edge_index:
            return abs(first.position_from_first - second.position_from_first)
        a0, a1, a_length = self.edges[first.edge_index]
        b0, b1, b_length = self.edges[second.edge_index]
        a = (first.position_from_first, a_length - first.position_from_first)
        b = (second.position_from_first, b_length - second.position_from_first)
        return float(min(
            a[0] + self._node_distances[a0, b0] + b[0],
            a[0] + self._node_distances[a0, b1] + b[1],
            a[1] + self._node_distances[a1, b0] + b[0],
            a[1] + self._node_distances[a1, b1] + b[1],
        ))


def encode_phylo_means(model, soft_targets: list[torch.Tensor], indices: np.ndarray, device: torch.device) -> np.ndarray:
    """Encode a batch of taxa deterministically with the PHYLTER phylogenetic mean."""
    index = torch.as_tensor(indices.tolist() if isinstance(indices, np.ndarray) else indices, dtype=torch.long)
    targets = [target.index_select(0, index).float().to(device) for target in soft_targets]
    model.eval()
    with torch.no_grad():
        output = model(targets, sample=False)
    return np.asarray(output["mu_phylo"].detach().cpu().tolist())


def encode_masked_taxon(model, soft_targets: list[torch.Tensor], taxon_index: int, masked_traits: set[int], device: torch.device) -> np.ndarray:
    """Encode one pseudo-fossil after hiding selected observed morphological characters."""
    targets = []
    for trait_index, target in enumerate(soft_targets):
        value = target[taxon_index:taxon_index + 1].float().to(device).clone()
        if trait_index in masked_traits:
            value.zero_()
        targets.append(value)
    model.eval()
    with torch.no_grad():
        output = model(targets, sample=False)
    return np.asarray(output["mu_phylo"].detach().cpu().tolist())[0]


def sample_masked_traits(
    ymask: torch.Tensor, taxon_index: int, missing_fraction: float,
    rng: np.random.Generator, *, mode: str = "total",
) -> tuple[set[int], int] | None:
    """Mask to a target total missing fraction, excluding already sparser taxa.

    Legacy archived experiments may explicitly request the additional-observed
    fraction. Total targets are rounded to the nearest whole character.
    """
    if not 0.0 <= missing_fraction <= 1.0:
        raise ValueError("Missing-data fractions must be in [0, 1].")
    observed = np.flatnonzero(np.asarray(ymask[taxon_index].detach().cpu().tolist(), dtype=bool))
    n_traits = ymask.shape[1]
    n_missing = n_traits - len(observed)
    if mode == "total":
        if n_missing / n_traits > missing_fraction:
            return None
        n_masked = int(round(missing_fraction * n_traits)) - n_missing
    elif mode == "additional_observed":
        n_masked = int(round(missing_fraction * len(observed)))
    else:
        raise ValueError(f"Unknown missingness mode: {mode}")
    masked = set(rng.choice(observed, size=n_masked, replace=False).tolist()) if n_masked else set()
    return masked, int(len(observed))
