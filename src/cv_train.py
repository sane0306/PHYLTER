"""Train and evaluate fixed cross-validation folds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from .evaluate import evaluate_predictions
from .losses import objective_terms
from .utils import ensure_dir, save_json


def subset_bundle_tensors(bundle: dict, indices: np.ndarray, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Subset the fixed-vocabulary tensors after preprocessing."""
    index = torch.as_tensor(indices.tolist() if isinstance(indices, np.ndarray) else indices, dtype=torch.long)
    mask = bundle["ymask"].bool().index_select(0, index).to(device)
    targets = [value.float().index_select(0, index).to(device) for value in bundle["Y_soft_list"]]
    tree = bundle["T_leaf"].float().index_select(0, index).index_select(1, index).to(device)
    return mask, targets, tree


def _objective_row(terms: dict[str, torch.Tensor | float]) -> dict[str, float]:
    return {name: float(value.item()) if isinstance(value, torch.Tensor) else float(value) for name, value in terms.items()}


def evaluate_cv_objective(model, bundle: dict, indices: np.ndarray, variant: str, loss_cfg: dict,
                          eta_max: float, epoch: int, epochs: int, device: torch.device) -> dict[str, float]:
    mask, targets, tree = subset_bundle_tensors(bundle, indices, device)
    model.eval()
    with torch.no_grad():
        out = model(targets, sample=False)
        return _objective_row(objective_terms(out, mask, targets, tree, variant, loss_cfg, eta_max, epoch, epochs))


def evaluate_partition(model, bundle: dict, indices: np.ndarray, evaluation: dict, device: torch.device) -> dict[str, float]:
    mask, targets, tree = subset_bundle_tensors(bundle, indices, device)
    model.eval()
    with torch.no_grad():
        out = model(targets, sample=False)
        metrics = evaluate_predictions(out, targets, mask, tree, evaluation["knn_k"])
    return {"n_taxa": int(len(indices)), **metrics}


def train_cv_run(model, bundle: dict, train_indices: np.ndarray, validation_indices: np.ndarray, variant: str,
                 config: dict, eta_max: float, out_dir: str | Path, device: torch.device,
                 persist: bool = False, evaluate_during_training: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optimize only the training partition and optionally evaluate the validation partition."""
    out_dir = Path(out_dir)
    if persist:
        ensure_dir(out_dir)
    train_cfg, loss_cfg, evaluation = config["cv_training"], config["loss"], config["evaluation"]
    mask, targets, tree = subset_bundle_tensors(bundle, train_indices, device)
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    history, evaluation_rows = [], []
    epochs = int(train_cfg["epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(targets, sample=True)
        objective = objective_terms(out, mask, targets, tree, variant, loss_cfg, eta_max, epoch, epochs)
        loss = objective["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite CV loss at epoch {epoch}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()
        history.append({"epoch": epoch, **_objective_row(objective), "lr": float(optimizer.param_groups[0]["lr"])})
        if evaluate_during_training and (epoch == 1 or epoch % int(train_cfg["eval_every"]) == 0 or epoch == epochs):
            validation_objective = evaluate_cv_objective(model, bundle, validation_indices, variant, loss_cfg, eta_max, epoch, epochs, device)
            validation = evaluate_partition(model, bundle, validation_indices, evaluation, device)
            evaluation_rows.append({"epoch": epoch, **validation_objective, **validation})
    history_df, evaluation_df = pd.DataFrame(history), pd.DataFrame(evaluation_rows)
    if persist:
        save_json(out_dir / "run_config.json", {**config, "variant": variant, "effective_eta": float(eta_max)})
        torch.save(model.state_dict(), out_dir / "final_model.pt")
        history_df.to_csv(out_dir / "train_history.csv", index=False)
        validation_path = out_dir / "validation_history.csv"
        if evaluation_df.empty:
            validation_path.unlink(missing_ok=True)
        else:
            evaluation_df.to_csv(validation_path, index=False)
    return history_df, evaluation_df
