"""Create the two models used in the manuscript."""
from torch import nn

from .model import PHYLTER, StandardVAE


def build_variant(name: str, cardinals: list[int], model_config: dict) -> nn.Module:
    if name == "standard_vae":
        settings = {key: value for key, value in model_config.items() if key != "phylo_dim"}
        return StandardVAE(cardinals=cardinals, **settings)
    if name == "phylter":
        return PHYLTER(cardinals=cardinals, **model_config)
    raise KeyError(f"Unknown model: {name}")
