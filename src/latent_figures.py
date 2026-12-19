"""Reusable numerical analyses of saved latent coordinates for manuscript figures."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Phylo
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from .config import load_config, project_path
from .latent_analysis import CLADE_COLORS, taxon_metadata
from .preprocess import load_processed_bundle
from .utils import norm_name

CLADE_ORDER = ("neosphenodontia", "dibamia", "gekkota", "scincoidea", "lacertoidea", "anguimorpha", "iguania", "serpentes")
MODEL_NAMES = {"phylo": "PHYLTER phylogenetic", "resid": "PHYLTER residual", "full": "VAE"}
FOSSIL_COLORS = {"mosasauria": "#d35f5fff", "polyglyphanodontia": "#d97abaff",
                 "stem_squamata": "#33cc33ff", "non_lepidosaurian_outgroups": "#ff8080ff", "other_fossils": "#888888ff"}
PLOT_COLORS = {**CLADE_COLORS, **FOSSIL_COLORS}


@dataclass
class LatentFigureData:
    spec: dict
    metadata: pd.DataFrame
    tree: object
    configs: dict

    @property
    def extant(self):
        return self.metadata.index[self.metadata.status.eq("Extant")].tolist()

    @property
    def fossils(self):
        return self.metadata.index[self.metadata.status.eq("Fossil")].tolist()

    @property
    def seed(self):
        return int(self.spec["representative_seed"])

    @property
    def seeds(self):
        return list(map(int, self.configs["phylo"]["training"]["model_seeds"]))

    def latent(self, space: str, seed: int) -> pd.DataFrame:
        config = self.configs[space]
        path = project_path(config["paths"]["output_root"]) / config["experiment_name"] / f"seed{seed}" / f"latent_{space}_final.csv"
        table = pd.read_csv(path)
        dims = [column for column in table if column.startswith(f"{space}_dim")]
        expected = int(config["model"]["latent_dim"])
        if space == "phylo":
            expected = int(config["model"]["phylo_dim"])
        elif space == "resid":
            expected -= int(config["model"]["phylo_dim"])
        if len(dims) != expected:
            raise ValueError(f"Unexpected latent dimension count in {path}: {len(dims)} instead of {expected}.")
        table["taxon_key"] = table["taxon"].map(norm_name)
        if table.taxon_key.duplicated().any() or set(table.taxon_key) != set(self.metadata.index):
            raise ValueError(f"Taxon mismatch in {path}.")
        aligned = table.set_index("taxon_key").loc[self.metadata.index, dims].astype(float)
        if not np.isfinite(aligned.to_numpy()).all():
            raise ValueError(f"Non-finite latent coordinates in {path}.")
        return aligned

    def tree_distances(self) -> np.ndarray:
        tips = {norm_name(str(tip.name)): tip for tip in self.tree.get_terminals()}
        return np.asarray([[self.tree.distance(tips[a], tips[b]) for b in self.extant] for a in self.extant], dtype=float)


def load_figures_data(dataset: str, config_path="configs/latent_figures.yaml", annotations: Path | None = None) -> LatentFigureData:
    spec = load_config(config_path)[dataset]
    phylter, vae = load_config(spec["phylter_config"]), load_config(spec["vae_config"])
    bundle_path = project_path(phylter["paths"]["processed_bundle"])
    if bundle_path != project_path(vae["paths"]["processed_bundle"]):
        raise ValueError("PHYLTER and Standard VAE must use the same processed matrix.")
    bundle = load_processed_bundle(bundle_path)
    metadata = taxon_metadata(bundle)
    metadata["taxon_key"] = metadata["taxon"].map(norm_name)
    if metadata.taxon_key.duplicated().any():
        raise ValueError("Normalized taxon labels are not unique.")
    metadata = metadata.set_index("taxon_key")
    tree = Phylo.read(str(project_path(phylter["paths"]["tree"])), "newick")
    if {norm_name(str(tip.name)) for tip in tree.get_terminals()} != set(metadata.index[metadata.status.eq("Extant")]):
        raise ValueError("Tree tips and extant taxa in the matrix differ.")
    if list(phylter["training"]["model_seeds"]) != list(vae["training"]["model_seeds"]):
        raise ValueError("Model seed sets differ.")
    metadata["reference_clade"] = ""
    metadata["fossil_group"] = "other_fossils"
    metadata["display_order"] = np.arange(len(metadata))
    metadata["label"] = False
    for group in FOSSIL_COLORS:
        for name in spec.get(group, []):
            key = norm_name(name)
            if key not in metadata.index or metadata.loc[key, "status"] != "Fossil":
                raise ValueError(f"Focal fossil {name} is absent from the processed matrix.")
            metadata.loc[key, "fossil_group"] = group
    annotation_path = annotations or (project_path(spec["fossil_annotations"]) if spec.get("fossil_annotations") else None)
    if annotation_path:
        annotation = pd.read_csv(annotation_path)
        annotation["taxon_key"] = annotation["taxon"].map(norm_name)
        if annotation.taxon_key.duplicated().any() or not set(annotation.taxon_key).issubset(metadata.index[metadata.status.eq("Fossil")]):
            raise ValueError("Fossil annotations must identify unique fossils in the matrix.")
        annotation = annotation.set_index("taxon_key")
        for column in ("reference_clade", "fossil_group", "display_order", "label"):
            if column in annotation:
                values = annotation[column].dropna()
                if column in {"reference_clade", "fossil_group"}:
                    values = values.map(norm_name)
                    allowed = set(CLADE_COLORS) if column == "reference_clade" else set(FOSSIL_COLORS)
                    if not set(values).issubset(allowed):
                        raise ValueError(f"Unknown {column} values: {set(values) - allowed}")
                elif column == "label":
                    values = values.astype(str).str.lower().isin(["true", "1", "yes"])
                else:
                    values = pd.to_numeric(values, errors="raise")
                metadata.loc[values.index, column] = values
    return LatentFigureData(spec, metadata, tree, {"phylo": phylter, "resid": phylter, "full": vae})


def pairwise_distances(data: LatentFigureData, space: str, seed: int) -> pd.DataFrame:
    extant = data.extant
    coords = data.latent(space, seed).loc[extant].to_numpy()
    i, j = np.triu_indices(len(extant), k=1)
    return pd.DataFrame({"model": MODEL_NAMES[space], "seed": seed, "taxon_1": np.asarray(extant)[i],
                         "taxon_2": np.asarray(extant)[j], "patristic_distance": data.tree_distances()[i,j],
                         "latent_euclidean_distance": cdist(coords, coords)[i,j]})


def taxonwise_metrics(data: LatentFigureData, k=5) -> pd.DataFrame:
    extant = data.extant
    if len(extant) <= k:
        raise ValueError(f"Taxon-wise k-NN requires more than {k} extant taxa.")
    tree = data.tree_distances()
    tree_order = tree.copy()
    np.fill_diagonal(tree_order, np.inf)
    tree_neighbors = np.argsort(tree_order, axis=1, kind="stable")[:, :k]
    rows = []
    for space, model in MODEL_NAMES.items():
        for seed in data.seeds:
            coords = data.latent(space, seed).loc[extant].to_numpy()
            dist = cdist(coords, coords)
            latent_order = dist.copy()
            np.fill_diagonal(latent_order, np.inf)
            latent_neighbors = np.argsort(latent_order, axis=1, kind="stable")[:, :k]
            rho = []
            for i in range(len(extant)):
                others = np.arange(len(extant)) != i
                rho.append(spearmanr(tree[i, others], dist[i, others]).statistic)
            tkp = [len(set(a) & set(b))/k for a,b in zip(tree_neighbors, latent_neighbors)]
            rows.append(pd.DataFrame({"taxon": extant, "clade": data.metadata.loc[extant,"plot_clade"].to_numpy(),
                                      "model": model, "seed": seed, "rho": rho, "tkp": tkp, "k": k}))
    return pd.concat(rows, ignore_index=True)


def fossil_distances(data: LatentFigureData, space: str, seed: int, fossils=None, extant=None) -> pd.DataFrame:
    fossils = data.fossils if fossils is None else list(fossils)
    extant = data.extant if extant is None else list(extant)
    coords = data.latent(space, seed)
    return pd.DataFrame(cdist(coords.loc[fossils], coords.loc[extant]), index=fossils, columns=extant)


def fossil_color_assignments(data: LatentFigureData) -> pd.DataFrame:
    """Use the same reference-group colour across models when >=60% of seeds agree."""
    meta = data.metadata.copy()
    meta["plot_group"] = meta["plot_clade"]
    extant_labels = meta.loc[data.extant, "plot_clade"]
    counts = {taxon: 0 for taxon in data.fossils}
    known_reference = meta.loc[data.fossils, "reference_clade"].isin(CLADE_COLORS)
    if known_reference.any():
        for seed in data.seeds:
            matrix = fossil_distances(data, "phylo", seed)
            closest = matrix.idxmin(axis=1).map(extant_labels)
            for taxon in known_reference[known_reference].index:
                counts[taxon] += int(closest.loc[taxon] == meta.loc[taxon, "reference_clade"])
    meta["reference_match_seeds"] = pd.Series(counts, dtype="Int64")
    for taxon in data.fossils:
        group = meta.at[taxon, "fossil_group"]
        if group == "other_fossils" and known_reference.loc[taxon] and counts[taxon] >= np.ceil(0.6*len(data.seeds)):
            group = meta.at[taxon, "reference_clade"]
        meta.at[taxon, "plot_group"] = group
    return meta


def ordered_extant(data: LatentFigureData) -> list[str]:
    meta = data.metadata.loc[data.extant].copy()
    meta["rank"] = meta.plot_clade.map({clade:i for i,clade in enumerate(CLADE_ORDER)}).fillna(len(CLADE_ORDER))
    return meta.sort_values(["rank", "family", "taxon"]).index.tolist()
