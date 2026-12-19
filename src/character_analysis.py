"""Posterior means and categorical state responses from a saved PHYLTER model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .config import project_path
from .decoder_traversal import decoder_probabilities
from .preprocess import load_processed_bundle
from .train import resolve_device
from .variants import build_variant
from .utils import norm_name


def load_character_model(data):
    config = data.configs["phylo"]
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    device = resolve_device(config["training"]["device"])
    model = build_variant("phylter", bundle["cardinals"], config["model"]).to(device)
    path = project_path(config["paths"]["output_root"]) / config["experiment_name"] / f"seed{data.seed}" / "final_model.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    with torch.inference_mode():
        mu, _ = model.encode([value.to(device).float() for value in bundle["Y_soft_list"]])
    return model, bundle, mu


def taxon_indices(bundle, taxa):
    index = {norm_name(name): i for i, name in enumerate(bundle["leaf_names"])}
    return [index[norm_name(name)] for name in taxa]


@torch.inference_mode()
def observed_state_responses(model, bundle, mu, taxa, characters):
    """Vary one axis to each focal taxon's actual coordinate; hold others at extant means."""
    focal = mu[taxon_indices(bundle, taxa)]
    extant = mu.index_select(0, torch.as_tensor(bundle["phylo_taxon_indices"], dtype=torch.long, device=mu.device))
    center = extant.mean(0, keepdim=True)
    baseline = decoder_probabilities(model, center)
    observed = [bundle["Y_soft_list"][j][taxon_indices(bundle,taxa)].gt(0).to(mu.device) for j in characters]
    rows = []
    for axis in range(mu.shape[1]):
        z = center.expand(len(taxa), -1).clone()
        z[:, axis] = focal[:, axis]
        decoded = decoder_probabilities(model, z)
        for j, states in zip(characters, observed):
            p0 = (baseline[j] * states).sum(1)
            p = (decoded[j] * states).sum(1)
            values = (p - p0).cpu().tolist()
            for taxon, value, observed_flag, state_mask in zip(taxa, values, states.any(1).cpu().tolist(), states.cpu().tolist()):
                state_set = [bundle["rev_maps"][j][k] for k, present in enumerate(state_mask) if present]
                rows.append({"taxon": taxon, "character_number": j+1, "dimension": axis+1,
                             "observed_state": "|".join(map(str,state_set)) if observed_flag else "?",
                             "delta_probability": value if observed_flag else np.nan})
    return pd.DataFrame(rows)


@torch.inference_mode()
def residual_shared_responses(model, bundle, mu, groups, axis: int, orientation: int):
    """Compute max shared state probability and change from extant-mean coordinate."""
    extant = mu.index_select(0, torch.as_tensor(bundle["phylo_taxon_indices"],dtype=torch.long,device=mu.device))
    center = extant.mean(0, keepdim=True)
    sd = extant.std(0, unbiased=True)[axis]
    if sd <= 0:
        raise ValueError("Residual dimension has zero extant SD.")
    baseline = decoder_probabilities(model, center)
    grid = torch.linspace(-3,3,321,device=mu.device)
    paths = center.expand(len(grid), -1).clone()
    paths[:,axis] += grid * sd * orientation
    curve_probs = decoder_probabilities(model, paths)
    group_probs, coordinates = {}, {}
    for group, taxa in groups.items():
        ids = taxon_indices(bundle, taxa)
        z = center.expand(len(ids),-1).clone()
        z[:,axis] = mu[ids,axis]
        coordinates[group] = ((mu[ids,axis] - center[0,axis]) / sd * orientation).cpu().tolist()
        group_probs[group] = decoder_probabilities(model,z)
    rows, curves, points = [], [], []
    for j, count in enumerate(bundle["cardinals"]):
        if not count:
            continue
        m = group_probs["Mosasauria"][j].mean(0)
        s = group_probs["Serpentes"][j].mean(0)
        shared = torch.minimum(m,s)
        selected = int(shared.argmax())
        freqs = []
        for group in ("Mosasauria","Serpentes"):
            observed = bundle["Y_soft_list"][j][taxon_indices(bundle,groups[group])]
            valid = observed.sum(1)>0
            freqs.append(float(observed[valid,selected].mean()) if valid.any() else np.nan)
        rows.append({"character":j+1,"state":bundle["rev_maps"][j][selected],"shared_probability":float(shared[selected]),
                     "baseline_probability":float(baseline[j][0,selected]),"delta":float(shared[selected]-baseline[j][0,selected]),
                     "mosasauria_observed_frequency":freqs[0],"serpentes_observed_frequency":freqs[1]})
        for group, taxa in groups.items():
            probabilities = group_probs[group][j][:, selected].cpu().tolist()
            points.append(pd.DataFrame({"character": j+1, "state": bundle["rev_maps"][j][selected],
                                        "group": group, "taxon": taxa, "coordinate": coordinates[group],
                                        "probability": probabilities}))
        for state in range(count):
            curves.append(pd.DataFrame({"character":j+1,"state":bundle["rev_maps"][j][state],
                                        "coordinate":grid.cpu().tolist(),"probability":curve_probs[j][:,state].cpu().tolist()}))
    return pd.DataFrame(rows), pd.concat(curves,ignore_index=True), coordinates, pd.concat(points,ignore_index=True)
