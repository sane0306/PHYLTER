"""Dataset-independent latent projections and the paper's taxonomic palette."""
from __future__ import annotations

import numpy as np
import pandas as pd

CLADE_COLORS = {
    "neosphenodontia": "#8c564bff",
    "gekkota": "#2ca02cff",
    "dibamia": "#c6e9afff",
    "scincoidea": "#ff7f0eff",
    "lacertoidea": "#17becfff",
    "anguimorpha": "#1f77b4ff",
    "iguania": "#9467bdff",
    "serpentes": "#bcbd22ff",
}


def taxon_metadata(bundle: dict) -> pd.DataFrame:
    taxa = bundle["leaf_names"]
    extant = np.zeros(len(taxa), dtype=bool)
    extant[np.asarray([int(index) for index in bundle["phylo_taxon_indices"]], dtype=int)] = True
    frame = pd.DataFrame({
        "taxon": taxa, "clade": bundle["clade_labels"],
        "family": bundle["family_labels"],
        "status": np.where(extant, "Extant", "Fossil"),
    })
    frame["plot_clade"] = frame["clade"].fillna("unknown").str.lower().str.strip()
    # Infer missing extant labels only from a uniquely assigned extant family.
    known = frame.loc[extant & frame["plot_clade"].isin(CLADE_COLORS)]
    family_clades = known.groupby("family")["plot_clade"].agg(lambda values: set(values))
    for index in frame.index[extant & frame["plot_clade"].eq("unknown")]:
        family = frame.at[index, "family"]
        candidates = family_clades.get(family, set()) if family != "unknown" else set()
        if len(candidates) == 1:
            frame.at[index, "plot_clade"] = next(iter(candidates))
    return frame


def umap_coordinates(latent: np.ndarray, *, n_neighbors: int = 45,
                     min_dist: float = 0.45, spread: float = 1.0,
                     random_state: int = 0, fit_mask: np.ndarray | None = None) -> np.ndarray:
    """Reproduce the supplied Notebook's standardized Euclidean UMAP."""
    from sklearn.preprocessing import StandardScaler
    from umap import UMAP

    latent = np.asarray(latent, dtype=float)
    if latent.ndim != 2 or len(latent) < 4 or not np.isfinite(latent).all():
        raise ValueError("UMAP requires at least four taxa with finite latent coordinates.")
    fit_values = latent if fit_mask is None else latent[np.asarray(fit_mask, dtype=bool)]
    if len(fit_values) < 2:
        raise ValueError("At least two taxa are needed for UMAP standardization.")
    standardized = StandardScaler().fit(fit_values).transform(latent)
    return UMAP(n_neighbors=min(n_neighbors, len(latent) - 1), min_dist=min_dist,
                spread=spread, random_state=random_state).fit_transform(standardized)


def plot_latent_panel(frame: pd.DataFrame, x: str, y: str, title: str, labels: str = "fossil"):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.spatial import ConvexHull, QhullError

    fig, ax = plt.subplots(figsize=(9, 7))
    clades = frame.get("plot_clade", frame["clade"]).fillna("unknown").str.lower().str.strip()
    colors = {clade: CLADE_COLORS.get(clade, "#808080ff") for clade in clades.unique()}
    for clade, color in colors.items():
        points = frame.loc[clades.eq(clade) & frame.status.eq("Extant"), [x, y]].to_numpy()
        if len(np.unique(points, axis=0)) >= 3:
            try:
                boundary = points[ConvexHull(points).vertices]
                ax.fill(boundary[:, 0], boundary[:, 1], color=color, alpha=0.13, zorder=1)
            except QhullError:
                pass
    texts = []
    for clade, color in colors.items():
        for status, marker, size in [("Extant", "o", 52), ("Fossil", "^", 72)]:
            subset = frame.loc[clades.eq(clade) & frame.status.eq(status)]
            if subset.empty:
                continue
            ax.scatter(subset[x], subset[y], marker=marker, s=size, color=color,
                       edgecolor="black" if status == "Fossil" else "none", linewidth=0.5, zorder=3)
            if labels == "all" or (labels == "fossil" and status == "Fossil"):
                texts.extend(ax.text(row[x], row[y], row["taxon"], fontsize=6.3) for _, row in subset.iterrows())
    if texts:
        try:
            from adjustText import adjust_text
        except ImportError:
            pass
        else:
            adjust_text(texts, ax=ax, arrowprops={"arrowstyle": "-", "color": "0.45", "lw": 0.35})
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=clade.capitalize())
               for clade, color in colors.items()]
    handles += [Line2D([], [], marker=marker, linestyle="none", color="black", label=status)
                for status, marker in [("Extant", "o"), ("Fossil", "^")]]
    ax.legend(handles=handles, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set(xlabel=x, ylabel=y, title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="0.90", zorder=0)
    fig.tight_layout()
    return fig
