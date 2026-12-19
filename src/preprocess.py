"""Species-level morphology and molecular-tree preprocessing from L20."""
from __future__ import annotations

import pickle
import re
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio import Phylo

from .dataset import remap_columns_to_dense_int, tensors_for_training_from_S
from .utils import norm_name
from .morphology import read_morphology_matrix
from .teacher_tree import validate_matrix_tree_topology


def build_species_morphology(
    df_raw: pd.DataFrame,
    taxon_col: str = "Taxon",
    extant_col: str = "Extant/Extinct",
    trait_regex: str = r"^Mor\.(\d+)$",
    extant_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the Notebook's extant-only and trait-column selection rules."""
    df = df_raw.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if taxon_col not in df.columns:
        raise ValueError(f"Taxon column '{taxon_col}' was not found.\nAvailable columns:\n{list(df.columns)}")
    if extant_only:
        if extant_col not in df.columns:
            raise ValueError(f"Extant/extinct column '{extant_col}' was not found.")
        extant_values = df[extant_col].astype(str).str.strip().str.lower()
        mask = extant_values.isin(["extant", "e", "living", "recent"])
        if mask.sum() == 0:
            raise ValueError("Please check the coding of the Extant/Extinct column.")
        df = df.loc[mask].copy()
    pattern = re.compile(trait_regex)
    numbered_columns = [(int(match.group(1)), column) for column in df.columns if (match := pattern.match(str(column)))]
    if not numbered_columns:
        raise ValueError(f"No morphological character columns matched {trait_regex}")
    trait_cols = [column for _, column in sorted(numbered_columns)]
    if df[taxon_col].isna().any():
        raise ValueError("The morphology table contains missing taxon names.")
    taxon_norm = df[taxon_col].astype(str).str.strip().map(norm_name)
    if taxon_norm.eq("").any():
        raise ValueError("The morphology table contains empty taxon names.")
    duplicates = taxon_norm[taxon_norm.duplicated(keep=False)]
    if len(duplicates) > 0:
        raise ValueError("Species-level morphology table contains duplicated taxa.")
    morphology = df[trait_cols].copy()
    morphology.index = taxon_norm
    metadata_columns = [
        column for column in [taxon_col, "Genus", "Clade", "Family", "Low_Family", extant_col]
        if column in df.columns
    ]
    metadata = df[metadata_columns].copy()
    metadata.index = taxon_norm
    return morphology, metadata


def check_species_tree_matching(morphology: pd.DataFrame, tree: Any) -> dict[str, list[str]]:
    """Return the same matching sets used by L20's pre-training sanity check."""
    morph_taxa = list(morphology.index)
    tips_raw = [tip.name for tip in tree.get_terminals()]
    if any(tip is None or not str(tip).strip() for tip in tips_raw):
        raise ValueError("The molecular tree contains an unnamed terminal.")
    tips_norm = [norm_name(tip) for tip in tips_raw]
    if len(set(tips_norm)) != len(tips_norm):
        raise ValueError("The molecular tree contains duplicate normalized terminal names.")
    return {
        "matched": sorted(set(morph_taxa) & set(tips_norm)),
        "morphology_only": sorted(set(morph_taxa) - set(tips_norm)),
        "tree_only": sorted(set(tips_norm) - set(morph_taxa)),
        "tree_tips_raw": tips_raw,
        "tree_tips_norm": tips_norm,
    }


def align_species_to_tree(
    morphology: pd.DataFrame, metadata: pd.DataFrame, tree: Any
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    tips_raw = [tip.name for tip in tree.get_terminals()]
    tips_norm = [norm_name(tip) for tip in tips_raw]
    missing = [tip for tip in tips_norm if tip not in morphology.index]
    if missing:
        raise ValueError("Tree tips missing from morphology table:\n" + "\n".join(missing))
    return morphology.loc[tips_norm].copy(), metadata.loc[tips_norm].copy(), tips_raw


def patristic_distance(tree: Any, leaf_names_in_order: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build L20's mean-scaled all-node patristic-distance tensor."""
    name_to_clade = {clade.name: clade for clade in tree.get_terminals()}
    leaves = [name_to_clade[name] for name in leaf_names_in_order]
    internals = []
    for clade in tree.get_nonterminals():
        if clade.name is None:
            clade.name = f"INT_{len(internals)}"
        internals.append(clade)
    nodes = leaves + internals
    raw = np.zeros((len(nodes), len(nodes)), dtype=float)
    for i in range(len(nodes)):
        for j in range(i, len(nodes)):
            raw[i, j] = raw[j, i] = tree.distance(nodes[i], nodes[j])
    scale = float(raw[~np.eye(len(nodes), dtype=bool)].mean() + 1e-8)
    full = torch.tensor(raw / scale, dtype=torch.float32)
    leaves_idx = torch.arange(0, len(leaves), dtype=torch.long)
    internal_idx = torch.arange(len(leaves), len(nodes), dtype=torch.long)
    return full, leaves_idx, internal_idx, scale


def preprocess_to_bundle(
    morphology_path: str | Path, tree_path: str | Path, config: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Create the serialized L20 processed bundle and its two metadata tables."""
    morphology_path, tree_path = Path(morphology_path), Path(tree_path)
    df = read_morphology_matrix(morphology_path, config)
    with tree_path.open(encoding="utf-8") as handle:
        tree = Phylo.read(StringIO(handle.read()), "newick")
    validate_matrix_tree_topology(tree, df, config)
    morphology, metadata = build_species_morphology(
        df, taxon_col=config["taxon_col"], extant_col=config["extant_col"],
        trait_regex=config["trait_regex"], extant_only=config.get("extant_only", True),
    )
    matching = check_species_tree_matching(morphology, tree)
    # A molecular tree must never contain a taxon lacking morphology.  In the
    # all-taxa final refit, however, fossil taxa can legitimately have
    # morphology without a molecular-tree tip.  They are retained for the VAE
    # reconstruction/KL terms and excluded from tree-based quantities below.
    if matching["tree_only"]:
        raise ValueError("Tree tips missing from morphology. Resolve unmatched taxa before training.")
    include_morphology_only = bool(config.get("allow_morphology_only_taxa", False))
    if matching["morphology_only"] and not include_morphology_only:
        raise ValueError(
            "Morphology contains taxa without molecular-tree tips. "
            "Set allow_morphology_only_taxa: true only for an all-taxa refit "
            "where those taxa must be excluded from phylogenetic-distance terms."
        )

    leaves, metadata_leaves, tree_leaf_names = align_species_to_tree(morphology, metadata, tree)
    if include_morphology_only:
        tree_taxa = {norm_name(name) for name in tree_leaf_names}
        morphology_only = [taxon for taxon in morphology.index if taxon not in tree_taxa]
        if morphology_only:
            leaves = pd.concat([leaves, morphology.loc[morphology_only]], axis=0)
            metadata_leaves = pd.concat([metadata_leaves, metadata.loc[morphology_only]], axis=0)
        # Retain raw molecular-tree tip names for extant taxa and normalized
        # morphology names for taxa lacking a tree tip (normally fossils).
        leaf_names = list(tree_leaf_names) + morphology_only
    else:
        leaf_names = list(tree_leaf_names)
    compact_parentheses = config.get("compact_parentheses", True)
    _, cardinals, fwd_maps, rev_maps = remap_columns_to_dense_int(leaves, compact_parentheses=compact_parentheses)
    hard, ymask, soft = tensors_for_training_from_S(
        leaves, fwd_maps, device=torch.device("cpu"), compact_parentheses=compact_parentheses,
    )
    full, leaf_idx, _, scale = patristic_distance(tree, list(tree_leaf_names))
    tree_leaf = full[leaf_idx][:, leaf_idx].clone()
    def labels(column: str) -> pd.Series:
        return metadata_leaves[column].fillna("Unknown").astype(str).map(norm_name).reset_index(drop=True) if column in metadata_leaves else pd.Series(["unknown"] * len(metadata_leaves))
    clade, family = labels("Clade"), labels("Family")
    clade_to_id = {label: i for i, label in enumerate(sorted(clade.unique()))}
    family_to_id = {label: i for i, label in enumerate(sorted(family.unique()))}
    bundle = {
        "data_version": config["data_version"], "Y_hard": hard.cpu(), "ymask": ymask.cpu(),
        "Y_soft_list": [tensor.cpu() for tensor in soft], "T_leaf": tree_leaf.cpu(),
        # Indices of taxa with molecular-tree distances.  For the original
        # extant-only workflow this is simply every taxon.
        "phylo_taxon_indices": torch.arange(len(tree_leaf_names), dtype=torch.long),
        "leaf_names": list(leaf_names), "trait_names": list(leaves.columns), "cardinals": list(map(int, cardinals)),
        "fwd_maps": fwd_maps, "rev_maps": rev_maps, "clade_labels": list(clade), "family_labels": list(family),
        "clade_ids": torch.tensor([clade_to_id[x] for x in clade], dtype=torch.long),
        "family_ids": torch.tensor([family_to_id[x] for x in family], dtype=torch.long),
        "clade_to_id": clade_to_id, "family_to_id": family_to_id, "config": config, "T_scale": scale,
    }
    taxon_metadata = pd.DataFrame({"taxon": leaf_names, "clade": clade, "family": family})
    trait_metadata = pd.DataFrame({"trait": list(leaves.columns), "cardinality": cardinals})
    return bundle, taxon_metadata, trait_metadata


def save_processed_bundle(bundle: dict[str, Any], taxon_metadata: pd.DataFrame, trait_metadata: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(bundle, handle)
    stem = path.with_suffix("")
    taxon_metadata.to_csv(stem.with_name(stem.name + "_taxon_metadata.csv"), index=False)
    trait_metadata.to_csv(stem.with_name(stem.name + "_trait_metadata.csv"), index=False)


def load_processed_bundle(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)
