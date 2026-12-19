"""Categorical VAE architecture shared by Standard VAE and PHYLTER."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

import torch
from torch import nn


class ProbabilityWeightedEmbeddingFeaturizer(nn.Module):
    """Per-character learnable state embeddings weighted by observed probabilities."""

    def __init__(self, cardinals: list[int], d_embed: int = 8) -> None:
        super().__init__()
        self.cardinals, self.d = list(map(int, cardinals)), int(d_embed)
        self.tables = nn.ModuleList([nn.Embedding(max(cardinality, 1), self.d) for cardinality in self.cardinals])
        for embedding in self.tables:
            nn.init.xavier_uniform_(embedding.weight)
        self.out_dim = len(self.cardinals) * self.d

    def forward(self, soft_targets: list[torch.Tensor]) -> torch.Tensor:
        if len(soft_targets) != len(self.cardinals):
            raise ValueError("Y_soft_list and cardinals must have the same length.")
        batch_size, features = soft_targets[0].shape[0], []
        for cardinality, embedding, probabilities in zip(self.cardinals, self.tables, soft_targets):
            if cardinality <= 1:
                feature = torch.zeros(batch_size, self.d, device=probabilities.device, dtype=embedding.weight.dtype)
            else:
                if probabilities.ndim != 2 or probabilities.shape[1] != cardinality:
                    raise ValueError(f"Expected probability matrix with K={cardinality}, got {tuple(probabilities.shape)}")
                probabilities = probabilities.to(device=embedding.weight.device, dtype=embedding.weight.dtype)
                feature = probabilities @ embedding.weight[:cardinality]
            features.append(feature)
        return torch.cat(features, dim=1)


class SharedCategoricalDecoder(nn.Module):
    """Shared decoder trunk followed by character-specific categorical heads."""

    def __init__(self, cardinals: list[int], in_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.cardinals = list(map(int, cardinals))
        self.shared_trunk = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.1))
        self.output_heads = nn.ModuleList([nn.Identity() if cardinality <= 1 else nn.Linear(hidden_dim, cardinality) for cardinality in self.cardinals])

    def forward(self, z: torch.Tensor) -> list[Optional[torch.Tensor]]:
        hidden = self.shared_trunk(z)
        return [None if cardinality <= 1 else head(hidden) for cardinality, head in zip(self.cardinals, self.output_heads)]


class StandardVAE(nn.Module):
    """Unpartitioned morphological VAE used for every Standard VAE experiment."""

    def __init__(self, cardinals: list[int], latent_dim: int = 8, d_embed: int = 8,
                 hidden_dim: int = 128, decoder_hidden_dim: int = 96) -> None:
        super().__init__()
        self.cardinals = list(map(int, cardinals))
        self.latent_dim = int(latent_dim)
        self.phylo_dim = self.resid_dim = 0
        self.featurizer = ProbabilityWeightedEmbeddingFeaturizer(self.cardinals, d_embed)
        # Keep existing parameter names so archived weight files still load.
        self.encoder = nn.Sequential(OrderedDict([
            ("0", nn.Linear(self.featurizer.out_dim, hidden_dim)),
            ("1", nn.LayerNorm(hidden_dim)),
            ("2", nn.LeakyReLU(0.1)),
            ("4", nn.Linear(hidden_dim, hidden_dim)),
            ("5", nn.LayerNorm(hidden_dim)),
            ("6", nn.LeakyReLU(0.1)),
        ]))
        self.mu = nn.Linear(hidden_dim, self.latent_dim)
        self.logvar = nn.Linear(hidden_dim, self.latent_dim)
        self.decoder = SharedCategoricalDecoder(self.cardinals, self.latent_dim, decoder_hidden_dim)

    def encode(self, soft_targets: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(self.featurizer(soft_targets))
        return self.mu(hidden), self.logvar(hidden).clamp(-8.0, 8.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, sample: bool = True) -> torch.Tensor:
        return mu if not sample else mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, soft_targets: list[torch.Tensor], sample: bool = True) -> dict[str, Any]:
        mu, logvar = self.encode(soft_targets)
        z = self.reparameterize(mu, logvar, sample)
        return {"mu": mu, "logvar": logvar, "z": z, "logits_list": self.decoder(z)}


class PHYLTER(StandardVAE):
    """VAE whose latent coordinates are divided into phylogenetic and residual components."""

    def __init__(self, cardinals: list[int], latent_dim: int = 8, phylo_dim: int = 6,
                 d_embed: int = 8, hidden_dim: int = 128, decoder_hidden_dim: int = 96) -> None:
        if not 1 <= int(phylo_dim) < int(latent_dim):
            raise ValueError("PHYLTER requires at least one phylogenetic and one residual dimension.")
        super().__init__(cardinals, latent_dim, d_embed, hidden_dim, decoder_hidden_dim)
        self.phylo_dim = int(phylo_dim)
        self.resid_dim = self.latent_dim - self.phylo_dim

    def split_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return z[:, :self.phylo_dim], z[:, self.phylo_dim:]

    def forward(self, soft_targets: list[torch.Tensor], sample: bool = True) -> dict[str, Any]:
        result = super().forward(soft_targets, sample)
        mu_phylo, mu_resid = self.split_latent(result["mu"])
        lv_phylo, lv_resid = self.split_latent(result["logvar"])
        z_phylo, z_resid = self.split_latent(result["z"])
        result.update(mu_phylo=mu_phylo, mu_resid=mu_resid, lv_phylo=lv_phylo, lv_resid=lv_resid,
                      z_phylo=z_phylo, z_resid=z_resid)
        return result
