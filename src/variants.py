"""CV-only PHYLTER variants; the L20 PHYLTER class remains unchanged."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .model import ProbabilityWeightedEmbeddingFeaturizer, SharedCategoricalDecoder, PHYLTER


class StandardVAE(nn.Module):
    """Unsplit categorical VAE used only for the specified Stage 1 / ablation control."""

    variant_name = "standard_vae"

    def __init__(self, cardinals: list[int], latent_dim: int, d_embed: int, hidden_dim: int, decoder_hidden_dim: int, dropout: float = 0.0, dropout_embed: float = 0.0) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim); self.phylo_dim = 0; self.resid_dim = 0
        self.featurizer = ProbabilityWeightedEmbeddingFeaturizer(cardinals, d_embed, dropout_embed)
        self.encoder = nn.Sequential(
            nn.Linear(self.featurizer.out_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout),
        )
        self.mu, self.logvar = nn.Linear(hidden_dim, latent_dim), nn.Linear(hidden_dim, latent_dim)
        self.decoder = SharedCategoricalDecoder(cardinals, latent_dim, decoder_hidden_dim, dropout)

    def forward(self, soft_targets: list[torch.Tensor], sample: bool = True) -> dict[str, Any]:
        hidden = self.encoder(self.featurizer(soft_targets)); mu = self.mu(hidden); logvar = self.logvar(hidden).clamp(-8.0, 8.0)
        z = mu if not sample else mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return {"mu": mu, "logvar": logvar, "z": z, "z_phylo": None, "z_resid": None, "mu_phylo": None, "lv_phylo": None, "mu_resid": None, "lv_resid": None, "logits_list": self.decoder(z)}


def build_variant(name: str, cardinals: list[int], model_config: dict) -> nn.Module:
    """Construct one of the three approved variants without independence losses."""
    if name == "standard_vae":
        standard_config = {key: value for key, value in model_config.items() if key != "phylo_dim"}
        return StandardVAE(cardinals=cardinals, **standard_config)
    if name in {"split_vae", "phylter"}:
        return PHYLTER(cardinals=cardinals, **model_config)
    raise KeyError(f"Unknown variant: {name}")
