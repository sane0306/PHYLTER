"""The L20 PHYLTER architecture."""
from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn


class ProbabilityWeightedEmbeddingFeaturizer(nn.Module):
    """Per-character learnable state embeddings weighted by polymorphic probabilities."""
    def __init__(self, cardinals: list[int], d_embed: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.cardinals, self.d = list(map(int, cardinals)), int(d_embed)
        self.tables = nn.ModuleList([nn.Embedding(max(cardinality, 1), self.d) for cardinality in self.cardinals])
        for embedding in self.tables:
            nn.init.xavier_uniform_(embedding.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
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
        return self.dropout(torch.cat(features, dim=1))


class SharedCategoricalDecoder(nn.Module):
    """Notebook shared decoder trunk followed by character-specific categorical heads."""
    def __init__(self, cardinals: list[int], in_dim: int, hidden_dim: int = 96, dropout: float = 0.0) -> None:
        super().__init__()
        self.cardinals = list(map(int, cardinals))
        self.shared_trunk = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout))
        self.output_heads = nn.ModuleList([nn.Identity() if cardinality <= 1 else nn.Linear(hidden_dim, cardinality) for cardinality in self.cardinals])

    def forward(self, z: torch.Tensor) -> list[Optional[torch.Tensor]]:
        hidden = self.shared_trunk(z)
        return [None if cardinality <= 1 else head(hidden) for cardinality, head in zip(self.cardinals, self.output_heads)]


class PHYLTER(nn.Module):
    """PHYlogeny-guided Latent Trait Encoding and Residualization VAE."""
    def __init__(
        self, cardinals: list[int], latent_dim: int = 8, phylo_dim: int = 6, d_embed: int = 16,
        hidden_dim: int = 128, decoder_hidden_dim: int = 96, dropout: float = 0.0, dropout_embed: float = 0.0,
    ) -> None:
        super().__init__()
        assert 1 <= int(phylo_dim) <= int(latent_dim)
        self.cardinals = list(map(int, cardinals)); self.latent_dim = int(latent_dim); self.phylo_dim = int(phylo_dim)
        self.resid_dim = self.latent_dim - self.phylo_dim
        self.featurizer = ProbabilityWeightedEmbeddingFeaturizer(self.cardinals, d_embed=d_embed, dropout=dropout_embed)
        self.encoder = nn.Sequential(
            nn.Linear(self.featurizer.out_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout),
        )
        self.mu, self.logvar = nn.Linear(hidden_dim, self.latent_dim), nn.Linear(hidden_dim, self.latent_dim)
        self.decoder = SharedCategoricalDecoder(self.cardinals, self.latent_dim, hidden_dim=decoder_hidden_dim, dropout=dropout)

    def encode(self, soft_targets: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(self.featurizer(soft_targets))
        return self.mu(hidden), self.logvar(hidden).clamp(-8.0, 8.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, sample: bool = True) -> torch.Tensor:
        return mu if not sample else mu + torch.randn_like(torch.exp(0.5 * logvar)) * torch.exp(0.5 * logvar)

    def split_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        return z[:, :self.phylo_dim], z[:, self.phylo_dim:] if self.resid_dim > 0 else None

    def forward(self, soft_targets: list[torch.Tensor], sample: bool = True) -> dict[str, Any]:
        mu, logvar = self.encode(soft_targets)
        z = self.reparameterize(mu, logvar, sample=sample)
        z_phylo, z_resid = self.split_latent(z)
        mu_phylo, lv_phylo = mu[:, :self.phylo_dim], logvar[:, :self.phylo_dim]
        mu_resid = mu[:, self.phylo_dim:] if self.resid_dim > 0 else None
        lv_resid = logvar[:, self.phylo_dim:] if self.resid_dim > 0 else None
        return {"mu": mu, "logvar": logvar, "z": z, "z_phylo": z_phylo, "z_resid": z_resid,
                "mu_phylo": mu_phylo, "lv_phylo": lv_phylo, "mu_resid": mu_resid, "lv_resid": lv_resid,
                "logits_list": self.decoder(z)}
