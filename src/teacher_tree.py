"""Construct an auditable molecular teacher tree from a morphology matrix.

The REA recipe collapses monophyletic congeners; the SEA recipe attaches
zero-length tips at congeneric MRCAs. Both retain directly matched taxa.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re
import unicodedata

import pandas as pd
from Bio import Phylo
from Bio.Phylo.BaseTree import Clade

from .morphology import read_morphology_matrix
from .config import project_path


def taxon_key(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().strip("'\"")
    text = text.replace("’", "'").replace("‐", "-").replace("–", "-")
    return re.sub(r"_+", "_", re.sub(r"\s+", "_", text)).casefold()


def _genus(name: str) -> str:
    return taxon_key(name).split("_", 1)[0]


def build_teacher_tree(matrix: pd.DataFrame, reference_tree, settings: dict, preprocess: dict):
    """Return the prepared tree and a mapping audit, without mutating inputs."""
    taxon_col = preprocess.get("taxon_col", "Taxon")
    status_col = preprocess.get("extant_col", "Extant/Extinct")
    if status_col not in matrix:
        raise ValueError(f"Missing living/fossil status column: {status_col}")
    valid = matrix.loc[matrix[taxon_col].notna()].copy()
    statuses = valid[status_col].astype(str).str.strip().str.casefold()
    if settings.get("strict_status", False):
        unknown = sorted(set(statuses) - {"extant", "extinct"})
        if unknown:
            raise ValueError(f"Unrecognized living/fossil statuses: {unknown}")
    living = statuses.isin(["extant", "e", "living", "recent"])
    if not living.any():
        raise ValueError("The matrix has no extant taxa.")
    extant = valid.loc[living].copy()
    excluded = valid.loc[~living, [taxon_col, status_col]].copy()
    names = extant[taxon_col].astype(str).str.strip().str.replace(" ", "_", regex=False).tolist()
    if any(not taxon_key(name) for name in names):
        raise ValueError("The extant morphology matrix contains an empty taxon name.")
    if len({taxon_key(name) for name in names}) != len(names):
        raise ValueError("The extant morphology matrix contains duplicate taxon names.")
    tree = deepcopy(reference_tree)
    tips = tree.get_terminals()
    by_name = {}
    by_genus = defaultdict(list)
    for tip in tips:
        if not tip.name or taxon_key(tip.name) in by_name:
            raise ValueError(f"The reference tree has an empty or duplicate tip: {tip.name!r}")
        by_name[taxon_key(tip.name)] = tip
        by_genus[_genus(tip.name)].append(tip)
    expected_tips = settings.get("expected_extant_taxa")
    if expected_tips is not None and len(names) != expected_tips:
        raise ValueError(f"Expected {expected_tips} extant taxa, found {len(names)}.")
    expected_source = settings.get("expected_reference_tips")
    if expected_source is not None and len(tips) != expected_source:
        raise ValueError(f"Expected {expected_source} source tips, found {len(tips)}.")
    policy = settings.get("genus_policy", "exact_only")
    if policy not in {"exact_only", "collapse_monophyletic", "attach_mrca"}:
        raise ValueError(f"Unknown genus policy: {policy}")
    aliases = {taxon_key(name): taxon_key(value) for name, value in settings.get("taxon_aliases", {}).items()}
    overrides = {taxon_key(name): value for name, value in (settings.get("mrca_overrides") or {}).items()}
    genus_column = settings.get("genus_column")
    genera = [str(value).strip() for value in extant[genus_column]] if genus_column else [_genus(name) for name in names]
    direct = {}
    for name in names:
        key = taxon_key(name)
        match = by_name.get(key) or by_name.get(aliases.get(key))
        if match is not None:
            direct[name] = match
    if len(set(direct.values())) != len(direct):
        raise ValueError("Multiple morphology taxa refer to the same reference-tree tip.")
    direct_tips = set(direct.values())
    records, operations, sensitivity = [], [], []
    for name, genus in zip(names, genera):
        key = taxon_key(name)
        if name in direct:
            tip = direct[name]
            method = "exact_species_tip" if taxon_key(tip.name) == key else "taxonomic_synonym"
            records.append({"morph_species": name, "Genus": genus, "mapping_status": "resolved", "mapping_method": method, "molecular_taxa": tip.name, "monophyletic": None, "extra_taxa_inside_mrca": "", "note": ""})
            operations.append((tip, name, "rename"))
            continue
        override = overrides.get(key)
        if override:
            missing = [source for source in override["species"] if taxon_key(source) not in by_name]
            if missing:
                raise ValueError(f"Explicit MRCA sources missing for {name}: {missing}")
            sources = [by_name[taxon_key(source)] for source in override["species"]]
        else:
            sources = by_genus.get(taxon_key(genus), [])
        node = tree.common_ancestor(sources) if sources else None
        descendants = set(node.get_terminals()) if node is not None else set()
        extra = sorted(tip.name for tip in descendants - set(sources))
        monophyletic = bool(sources) and not extra
        method, note, operation = "unresolved", "", None
        if policy == "exact_only" and not override:
            note = "No exact species correspondence."
        elif not sources:
            method, note = "no_congener_in_tree", "No molecular congener."
        elif override and not monophyletic:
            raise ValueError(f"Explicit MRCA clade for {name} is not monophyletic: {extra}")
        elif policy == "attach_mrca" and len(sources) == 1:
            method, note = "single_congener_unresolved", "The SEA attachment rule requires at least two congeners."
        elif policy == "attach_mrca":
            method, operation = "genus_MRCA_attachment", "attach"
        elif not monophyletic:
            method, note = "non_monophyletic_genus", "Genus MRCA contains other genera."
        elif descendants & direct_tips:
            method, note = "MRCA_conflicts_with_exact_match", "Collapse would remove a retained species."
        else:
            method = "special_six_species_genus_MRCA" if override else ("single_congener_tip" if len(sources) == 1 else "genus_MRCA")
            operation = "collapse"
        if operation:
            operations.append((node, name, operation))
        records.append({"morph_species": name, "Genus": genus, "mapping_status": "resolved" if operation else "unresolved", "mapping_method": method, "molecular_taxa": "; ".join(tip.name for tip in sources), "monophyletic": monophyletic, "extra_taxa_inside_mrca": "; ".join(extra), "note": note})
        if override and override.get("proxy_species") and node is not None:
            proxy = by_name[taxon_key(override["proxy_species"])]
            for target, tip in direct.items():
                if tip is proxy:
                    continue
                proxy_dist, mrca_dist = tree.distance(proxy, tip), tree.distance(node, tip)
                delta = abs(proxy_dist - mrca_dist)
                sensitivity.append({"morph_species": name, "target_species": target, "distance_proxy": proxy_dist, "distance_mrca": mrca_dist, "absolute_difference": delta, "relative_difference": delta / mrca_dist if mrca_dist > 0 else None})
    audit = pd.DataFrame(records)
    if (audit["mapping_status"] != "resolved").any():
        # Return the unmodified tree so the caller can save the complete audit before stopping.
        return tree, audit, excluded, pd.DataFrame(sensitivity)
    # Refuse overlapping collapses, which would silently remove another mapped OTU.
    collapses = [(node, name) for node, name, operation in operations if operation == "collapse"]
    for index, (node, name) in enumerate(collapses):
        for other, other_name in collapses[index + 1:]:
            if node is other or node in other.find_clades() or other in node.find_clades():
                raise ValueError(f"Overlapping MRCA collapses: {name}, {other_name}")
    for node, name, operation in operations:
        if operation == "rename":
            node.name = name
    for node, name, operation in operations:
        if operation == "collapse":
            node.clades = []
            node.name = name
        elif operation == "attach":
            node.clades.append(Clade(branch_length=0.0, name=name))
    retained = set(audit.loc[audit["mapping_status"] == "resolved", "morph_species"])
    if not retained:
        raise ValueError("No morphology taxa could be placed on the reference tree.")
    for tip in list(tree.get_terminals()):
        if tip.name not in retained:
            tree.prune(tip)
    if settings.get("ladderize", False):
        tree.ladderize()
    if {tip.name for tip in tree.get_terminals()} != retained or len(tree.get_terminals()) != len(retained):
        raise ValueError("Teacher-tree tips do not match the resolved morphology taxa.")
    if settings.get("tip_order_file"):
        order_path = project_path(settings["tip_order_file"])
        order = [line.strip() for line in order_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(order) != len(retained) or set(order) != retained:
            raise ValueError("The requested tip order does not contain exactly the resolved morphology taxa.")
        rank = {name: index for index, name in enumerate(order)}
        # Sorting sibling subtrees changes only the display/input order, not their relationships or edge lengths.
        for node in tree.get_nonterminals(order="postorder"):
            node.clades.sort(key=lambda child: min(rank[tip.name] for tip in child.get_terminals()))
        if [tip.name for tip in tree.get_terminals()] != order:
            raise ValueError("The requested tip order is incompatible with the supplied tree topology.")
    return tree, audit, excluded, pd.DataFrame(sensitivity)


def validate_topology(tree, settings: dict) -> None:
    """Validate specified sister-pair vs outgroup relationships on the prepared tree."""
    for anchors in settings.get("sister_groups", []):
        first, second, outgroup = anchors
        pair = tree.common_ancestor(first, second)
        all_three = tree.common_ancestor(first, second, outgroup)
        if pair is all_three or tree.common_ancestor(first, outgroup) is not all_three or tree.common_ancestor(second, outgroup) is not all_three:
            raise ValueError(f"Teacher-tree topology does not match (({first}, {second}), {outgroup}).")



def _matrix_clade_nodes(tree, matrix: pd.DataFrame, preprocess: dict):
    """Resolve the selected clades from all of their extant matrix taxa."""
    clades = preprocess.get("sister_clades")
    require_extant = preprocess.get("require_all_extant_tree_tips", False)
    if not clades and not require_extant:
        return []
    taxon_col = preprocess.get("taxon_col", "Taxon")
    status_col = preprocess.get("extant_col", "Extant/Extinct")
    living = matrix[status_col].astype(str).str.strip().str.casefold().isin(["extant", "e", "living", "recent"])
    extant = matrix.loc[living]
    tips = {taxon_key(tip.name): tip for tip in tree.get_terminals()}
    required_taxa = {taxon_key(name) for name in extant[taxon_col]}
    if require_extant and set(tips) != required_taxa:
        raise ValueError(f"Reference-tree tips differ from extant morphology taxa: missing={sorted(required_taxa - set(tips))}, extra={sorted(set(tips) - required_taxa)}")
    if not clades:
        return []
    if len(clades) != 3:
        raise ValueError("sister_clades must list the two sister groups followed by their sister clade.")
    clade_column = preprocess.get("clade_col", "Clade")
    nodes = []
    for label in clades:
        names = {taxon_key(name) for name in extant.loc[extant[clade_column].astype(str).str.casefold() == label.casefold(), taxon_col]}
        if not names or not names <= set(tips):
            raise ValueError(f"Reference tree lacks the required extant members of {label}.")
        group_tips = {tips[name] for name in names}
        node = tree.common_ancestor(list(group_tips))
        if set(node.get_terminals()) != group_tips:
            raise ValueError(f"The extant members of {label} are not monophyletic in the teacher tree.")
        nodes.append(node)
    return nodes


def validate_matrix_tree_topology(tree, matrix: pd.DataFrame, preprocess: dict) -> None:
    """Check the sister relationship of the specified extant clades."""
    nodes = _matrix_clade_nodes(tree, matrix, preprocess)
    if not nodes:
        return
    first, second, outgroup = nodes
    pair = tree.common_ancestor(first, second)
    all_three = tree.common_ancestor(first, second, outgroup)
    if pair is all_three or tree.common_ancestor(first, outgroup) is not all_three or tree.common_ancestor(second, outgroup) is not all_three:
        clades = preprocess["sister_clades"]
        raise ValueError(f"Expected sister relationship (({clades[0]}, {clades[1]}), {clades[2]}).")


def prepare_teacher_tree(morphology_path: Path, reference_path: Path, output_path: Path, audit_dir: Path, preprocess: dict, settings: dict) -> Path:
    matrix = read_morphology_matrix(morphology_path, preprocess)
    source = Phylo.read(reference_path, "newick")
    tree, audit, excluded, sensitivity = build_teacher_tree(matrix, source, settings, preprocess)
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_dir / "taxon_mapping.csv", index=False)
    unresolved = audit.loc[audit["mapping_status"] != "resolved"]
    unresolved.to_csv(audit_dir / "unresolved_taxa.csv", index=False)
    excluded.to_csv(audit_dir / "excluded_non_extant_taxa.csv", index=False)
    direct_names = set(audit.loc[audit["mapping_method"].isin(["exact_species_tip", "taxonomic_synonym"]), "molecular_taxa"])
    pd.DataFrame({"reference_taxon": [tip.name for tip in source.get_terminals() if tip.name not in direct_names]}).to_csv(audit_dir / "reference_taxa_without_exact_match.csv", index=False)
    summary = {
        "reference_tip_count": len(source.get_terminals()),
        "extant_matrix_count": len(audit),
        "excluded_non_extant_count": len(excluded),
        "mapping_method_counts": {str(method): int(count) for method, count in audit["mapping_method"].value_counts().items()},
        "unresolved_count": len(unresolved),
        "morphology_sha256": hashlib.sha256(morphology_path.read_bytes()).hexdigest(),
        "reference_tree_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    }
    (audit_dir / "tree_preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not sensitivity.empty:
        sensitivity.to_csv(audit_dir / "proxy_mrca_patristic_distances.csv", index=False)
        sensitivity.groupby("morph_species")[["absolute_difference", "relative_difference"]].agg(["mean", "median", "max"]).to_csv(audit_dir / "proxy_mrca_summary.csv")
    if not unresolved.empty:
        raise ValueError(f"Unresolved extant taxa: {unresolved['morph_species'].tolist()}; review {audit_dir / 'unresolved_taxa.csv'}.")
    validate_topology(tree, settings)
    validate_matrix_tree_topology(tree, matrix, preprocess)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit precision reproduces the original Notebook/Biopython Newick files.
    Phylo.write(tree, output_path, "newick", format_branch_length=settings.get("format_branch_length", "%1.5f"))
    saved = Phylo.read(output_path, "newick")
    if [tip.name for tip in saved.get_terminals()] != [tip.name for tip in tree.get_terminals()]:
        raise ValueError("Teacher-tree tip order changed during Newick serialization.")
    validate_topology(saved, settings)
    validate_matrix_tree_topology(saved, matrix, preprocess)
    summary["teacher_tree_sha256"] = hashlib.sha256(output_path.read_bytes()).hexdigest()
    if settings.get("tip_order_file"):
        summary["tip_order_sha256"] = hashlib.sha256(project_path(settings["tip_order_file"]).read_bytes()).hexdigest()
    (audit_dir / "tree_preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Teacher tree: {output_path} ({len(saved.get_terminals())} tips); audit: {audit_dir}")
    return output_path


def prepare_from_config(config: dict) -> Path:
    """Generate the teacher tree selected by a PHYLTER configuration."""
    settings = config.get("teacher_tree")
    if not settings or not config["paths"].get("reference_tree"):
        raise ValueError("The config must define paths.reference_tree and teacher_tree. For the SEA notebook recipe, use configs/sea_tree_from_source.yaml.")
    paths = config["paths"]
    return prepare_teacher_tree(
        project_path(paths["morphology"]), project_path(paths["reference_tree"]),
        project_path(paths["tree"]), project_path(settings["audit_dir"]),
        config["preprocess"], settings,
    )
