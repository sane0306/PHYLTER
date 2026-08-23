"""Train/evaluate CV folds without modifying the L20 full-data training path."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from .diagnostics import latent_diagnostics
from .losses import categorical_reconstruction_loss, kl_standard_normal, pairwise_dist_loss, ramp_schedule
from .metrics import categorical_reconstruction_accuracy, label_knn_accuracy, latent_distance_spearman, tree_knn_preservation
from .utils import ensure_dir


def subset_bundle_tensors(bundle: dict, indices: np.ndarray, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Subset all-data, fixed-vocabulary tensors only after preprocessing is complete."""
    index = torch.as_tensor(indices, dtype=torch.long)
    mask = bundle["ymask"].bool().index_select(0, index).to(device)
    targets = [value.float().index_select(0, index).to(device) for value in bundle["Y_soft_list"]]
    tree = bundle["T_leaf"].float().index_select(0, index).index_select(1, index).to(device)
    return mask, targets, tree


def _labels(bundle: dict, indices: np.ndarray, name: str) -> list[str]:
    values = bundle.get(name, ["Unknown"] * bundle["ymask"].shape[0])
    return [values[int(index)] for index in indices]


def _objective_terms(
    out: dict,
    mask: torch.Tensor,
    tree: torch.Tensor,
    variant: str,
    loss_cfg: dict,
    eta_max: float,
    epoch: int,
    epochs: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Calculate the CV objective for either a training or held-out partition."""
    recon = categorical_reconstruction_loss(out["logits_list"], mask, out["targets"])
    shared_beta = ramp_schedule(
        epoch,
        epochs,
        0.0,
        loss_cfg["beta_kl_final"],
        loss_cfg["beta_warmup_frac"],
        loss_cfg["beta_anneal_end_frac"],
    )
    if variant == "standard_vae":
        kl_phylo = kl_standard_normal(out["mu"], out["logvar"])
        kl_resid = torch.tensor(0.0, device=mask.device)
        distance = torch.tensor(0.0, device=mask.device)
        beta_phylo, beta_resid = shared_beta, 0.0
    else:
        kl_phylo = kl_standard_normal(out["mu_phylo"], out["lv_phylo"])
        kl_resid = kl_standard_normal(out["mu_resid"], out["lv_resid"])
        beta_phylo_final = loss_cfg.get("beta_phylo_final", loss_cfg["beta_kl_final"])
        beta_resid_final = loss_cfg.get("beta_resid_final", beta_phylo_final * loss_cfg.get("beta_resid_scale", 1.0))
        beta_phylo = ramp_schedule(epoch, epochs, 0.0, beta_phylo_final, loss_cfg["beta_warmup_frac"], loss_cfg["beta_anneal_end_frac"])
        beta_resid = ramp_schedule(epoch, epochs, 0.0, beta_resid_final, loss_cfg["beta_warmup_frac"], loss_cfg["beta_anneal_end_frac"])
        distance = (
            pairwise_dist_loss(out["mu_phylo"] if loss_cfg["dist_on_mu"] else out["z_phylo"], tree)
            if eta_max > 0
            else torch.tensor(0.0, device=mask.device)
        )
    loss = recon + beta_phylo * kl_phylo + beta_resid * kl_resid + float(eta_max) * distance
    return loss, {
        "loss": loss,
        "recon": recon,
        "kl_phylo": kl_phylo,
        "kl_resid": kl_resid,
        "dist_loss": distance,
        "beta": beta_phylo,
        "beta_phylo": beta_phylo,
        "beta_resid": beta_resid,
        "eta": float(eta_max),
    }


def _objective_row(terms: dict[str, torch.Tensor | float]) -> dict[str, float]:
    """Make scalar objective terms safe to write as a CSV row."""
    return {name: float(value.item()) if isinstance(value, torch.Tensor) else float(value) for name, value in terms.items()}


def evaluate_cv_objective(
    model,
    bundle: dict,
    indices: np.ndarray,
    variant: str,
    loss_cfg: dict,
    eta_max: float,
    epoch: int,
    epochs: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate the same objective on an inner-validation partition without updates."""
    mask, targets, tree = subset_bundle_tensors(bundle, indices, device)
    model.eval()
    with torch.no_grad():
        out = model(targets, sample=False)
        out["targets"] = targets
        _, terms = _objective_terms(out, mask, tree, variant, loss_cfg, eta_max, epoch, epochs)
    return _objective_row(terms)


def evaluate_partition(model, bundle: dict, indices: np.ndarray, variant: str, evaluation: dict, diagnostics: dict, device: torch.device) -> dict[str, float]:
    """Use held-out morphology only after all parameter updates have finished."""
    mask, targets, tree = subset_bundle_tensors(bundle, indices, device)
    model.eval()
    with torch.no_grad():
        out = model(targets, sample=not evaluation["use_mu_for_eval"])
        recon = categorical_reconstruction_loss(out["logits_list"], mask, targets)
        full = out["mu"] if evaluation["use_mu_for_eval"] else out["z"]
        phylo = out["mu_phylo"] if evaluation["use_mu_for_eval"] else out["z_phylo"]
        resid = out["mu_resid"] if evaluation["use_mu_for_eval"] else out["z_resid"]
        k_label = min(5, max(1, len(indices) - 1))
        knn_k = evaluation["knn_k"]
        result = {
            "n_taxa": int(len(indices)), "recon": float(recon.item()),
            "recon_accuracy": categorical_reconstruction_accuracy(out["logits_list"], mask, targets),
            "rho_full": latent_distance_spearman(full, tree),
            f"knn_tree_k{knn_k}_full": tree_knn_preservation(full, tree, knn_k),
            "knn_clade_full": label_knn_accuracy(full, _labels(bundle, indices, "clade_labels"), k_label),
            "knn_family_full": label_knn_accuracy(full, _labels(bundle, indices, "family_labels"), k_label),
            **latent_diagnostics(out["mu"], out["logvar"], **diagnostics),
        }
        if variant == "standard_vae":
            result.update({"rho_phylo": np.nan, "rho_resid": np.nan, f"knn_tree_k{knn_k}_phylo": np.nan, f"knn_tree_k{knn_k}_resid": np.nan,
                           "knn_clade_phylo": np.nan, "knn_clade_resid": np.nan, "knn_family_phylo": np.nan, "knn_family_resid": np.nan,
                           "resid_active_units": np.nan, "resid_active_unit_fraction": np.nan,
                           "resid_mean_mu_variance": np.nan, "resid_mean_kl_activity": np.nan,
                           "resid_kl_active_units": np.nan, "resid_posterior_collapse": np.nan})
        else:
            resid_diagnostics = latent_diagnostics(out["mu_resid"], out["lv_resid"], **diagnostics)
            result.update({
                "rho_phylo": latent_distance_spearman(phylo, tree), "rho_resid": latent_distance_spearman(resid, tree),
                f"knn_tree_k{knn_k}_phylo": tree_knn_preservation(phylo, tree, knn_k), f"knn_tree_k{knn_k}_resid": tree_knn_preservation(resid, tree, knn_k),
                "knn_clade_phylo": label_knn_accuracy(phylo, _labels(bundle, indices, "clade_labels"), k_label), "knn_clade_resid": label_knn_accuracy(resid, _labels(bundle, indices, "clade_labels"), k_label),
                "knn_family_phylo": label_knn_accuracy(phylo, _labels(bundle, indices, "family_labels"), k_label), "knn_family_resid": label_knn_accuracy(resid, _labels(bundle, indices, "family_labels"), k_label),
                **{f"resid_{name}": value for name, value in resid_diagnostics.items()},
            })
    return result


def train_cv_run(
    model, bundle: dict, train_indices: np.ndarray, validation_indices: np.ndarray, variant: str, config: dict, eta_max: float,
    out_dir: str | Path, device: torch.device, persist: bool = False, evaluate_during_training: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run one fixed seed/fold/candidate with train-only gradients and constant eta."""
    out_dir = Path(out_dir)
    if persist:
        ensure_dir(out_dir)
    train_cfg, loss_cfg, evaluation, diagnostic_cfg = config["cv_training"], config["loss"], config["evaluation"], config["diagnostics"]
    mask, targets, tree = subset_bundle_tensors(bundle, train_indices, device)
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    history, evaluation_rows = [], []
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train(); optimizer.zero_grad(set_to_none=True); out = model(targets, sample=True)
        out["targets"] = targets
        loss, objective = _objective_terms(out, mask, tree, variant, loss_cfg, eta_max, epoch, int(train_cfg["epochs"]))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite CV loss at epoch {epoch}: {loss.item()}")
        loss.backward(); grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"]); optimizer.step()
        history.append({"epoch": epoch, **_objective_row(objective), "grad_norm": float(grad_norm), "lr": float(optimizer.param_groups[0]["lr"])})
        if evaluate_during_training and (epoch == 1 or epoch % int(train_cfg["eval_every"]) == 0 or epoch == int(train_cfg["epochs"])):
            validation_objective = evaluate_cv_objective(
                model, bundle, validation_indices, variant, loss_cfg, eta_max, epoch, int(train_cfg["epochs"]), device
            )
            validation = evaluate_partition(model, bundle, validation_indices, variant, evaluation, diagnostic_cfg, device)
            evaluation_rows.append({"epoch": epoch, **validation_objective, **validation})
    history_df, evaluation_df = pd.DataFrame(history), pd.DataFrame(evaluation_rows)
    if persist:
        torch.save(model.state_dict(), out_dir / "final_model.pt")
        history_df.to_csv(out_dir / "train_history.csv", index=False)
        validation_path = out_dir / "validation_history.csv"
        if evaluation_df.empty:
            # An outer-test refit intentionally has no per-epoch validation set.
            # Do not leave behind a misleading one-byte, empty CSV.
            validation_path.unlink(missing_ok=True)
        else:
            evaluation_df.to_csv(validation_path, index=False)
    return history_df, evaluation_df
