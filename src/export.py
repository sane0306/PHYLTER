"""Persist L20-compatible configuration, histories, weights, and final latents."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from .evaluate import extract_latents
from .utils import ensure_dir, save_json


def save_run_config(run_dir: str | Path, config: dict, seed: int) -> None:
    save_json(Path(run_dir) / "run_config.json", {**config, "model_seed": int(seed)})


def save_latent_csvs(model, checkpoint_path: str | Path, soft_targets, metadata: pd.DataFrame, out_dir: str | Path, prefix: str, device: torch.device) -> None:
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    latents = extract_latents(model, [tensor.to(device) for tensor in soft_targets], sample=False)
    for space, array in latents.items():
        if array is None:
            continue
        columns = [f"{space}_dim{index}" for index in range(array.shape[1])]
        output = pd.concat([metadata.reset_index(drop=True), pd.DataFrame(array, columns=columns)], axis=1)
        output.to_csv(Path(out_dir) / f"latent_{space}_{prefix}.csv", index=False)


def save_histories(run_dir: str | Path, train_df: pd.DataFrame, eval_df: pd.DataFrame) -> None:
    run_dir = ensure_dir(run_dir)
    train_df.to_csv(run_dir / "train_history.csv", index=False)
    eval_df.to_csv(run_dir / "eval_history.csv", index=False)
