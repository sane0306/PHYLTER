"""General and taxon-centred categorical decoder traversals from the Methods."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import torch

STEPS = (-3, -2, -1, 0, 1, 2, 3)


def hellinger(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return ((p.sqrt() - q.sqrt()).square().sum(dim=-1) / 2).sqrt().clamp(0, 1)


def decoder_probabilities(model, z):
    return [None if k == 0 else z.new_ones((len(z), 1)) if k == 1 else torch.softmax(logits, dim=-1)
            for k, logits in zip(model.cardinals, model.decoder(z))]


@torch.inference_mode()
def traverse(model, bundle: dict, device: torch.device, *, mode: str = "general"):
    """Return scales, character responses and state probabilities for each axis.

    The general path is centred at the zero vector; the supplementary extant-mean
    path uses the mean extant posterior coordinate and maximum pairwise Hellinger.
    The taxon-specific path
    retains each taxon's posterior mean in all non-focal coordinates.
    """
    if mode not in {"general", "taxonwise", "extant_mean"}:
        raise ValueError(f"Invalid traversal mode: {mode}")
    model.eval()
    mu, _ = model.encode([target.to(device).float() for target in bundle["Y_soft_list"]])
    extant = torch.as_tensor(bundle["phylo_taxon_indices"], dtype=torch.long, device=device)
    if len(extant) < 2:
        raise ValueError("At least two extant taxa are required to estimate traversal scales.")
    sd = mu.index_select(0, extant).std(dim=0, unbiased=True)
    if not torch.isfinite(sd).all():
        raise ValueError("Non-finite extant posterior standard deviations.")
    if mode == "general":
        center = torch.zeros_like(mu[:1])
    elif mode == "extant_mean":
        center = mu.index_select(0, extant).mean(dim=0, keepdim=True)
    else:
        center = mu
    scales, responses, state_rows = [], [], []
    taxa = ["origin" if mode == "general" else "extant_mean"] if mode != "taxonwise" else bundle["leaf_names"]
    for axis, scale in enumerate(sd):
        dimension = (f"phylo_dim{axis}" if axis < model.phylo_dim else
                     f"resid_dim{axis - model.phylo_dim}") if model.phylo_dim else f"full_dim{axis}"
        scales.append({"dimension": dimension, "extant_mu_sd": scale.item(),
                       "extant_mu_mean": mu.index_select(0, extant)[:, axis].mean().item()})
        decoded = []
        for step in STEPS:
            z = center.clone()
            z[:, axis] += step * scale
            decoded.append(decoder_probabilities(model, z))
        for trait_index, trait in enumerate(bundle["trait_names"]):
            if model.cardinals[trait_index] == 0:
                continue
            probabilities = [blocks[trait_index] for blocks in decoded]
            if mode == "general":
                distance = hellinger(probabilities[0], probabilities[-1])
            else:
                distance = torch.stack([hellinger(a, b) for a, b in combinations(probabilities, 2)]).amax(dim=0)
            responses.append(pd.DataFrame({"dimension": dimension, "trait": trait, "taxon": taxa,
                                           "hellinger": distance.cpu().tolist()}))
            # General curves are compact; taxonwise mode stores only per-character Hellinger values.
            if mode != "taxonwise":
                states = bundle["rev_maps"][trait_index]
                for step, p in zip(STEPS, probabilities):
                    for state, probability in enumerate(p[0].cpu().tolist()):
                        state_rows.append({"dimension": dimension, "trait": trait,
                                           "state": states[state], "sigma_offset": step,
                                           "coordinate": center[0, axis].item() + step * scale.item(), "probability": probability})
    return pd.DataFrame(scales), pd.concat(responses, ignore_index=True), pd.DataFrame(state_rows)
