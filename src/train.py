"""Training orchestration with the exact L20 full-batch optimization loop."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.optim as optim

from .evaluate import evaluate_model
from .export import save_histories, save_latent_csvs, save_run_config
from .losses import categorical_reconstruction_loss, kl_standard_normal, pairwise_dist_loss, ramp_schedule
from .model import PHYLTER
from .seed import set_model_seed
from .utils import ensure_dir, save_json


def resolve_device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else "cpu" if value == "auto" else value)


def train_one_seed(model, ymask, soft_targets, tree_leaf, phylo_taxon_indices, config: dict, out_dir: str | Path, clade_labels, family_labels, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train a single initialized model; every tensor is full-batch as in L20."""
    out_dir = ensure_dir(out_dir); train_cfg, loss_cfg = config["training"], config["loss"]
    variant = config.get("variant", "phylter")
    if variant not in {"phylter", "standard_vae"}:
        raise ValueError(f"Unknown training variant: {variant}")
    if variant == "standard_vae" and int(config["model"]["phylo_dim"]) != int(config["model"]["latent_dim"]):
        raise ValueError("A standard_vae must set model.phylo_dim equal to model.latent_dim.")
    mask, targets, tree = ymask.to(device), [tensor.to(device) for tensor in soft_targets], tree_leaf.to(device)
    phylo_indices = torch.as_tensor(phylo_taxon_indices, dtype=torch.long, device=device)
    if tree.shape != (len(phylo_indices), len(phylo_indices)):
        raise ValueError("T_leaf shape must match the number of phylo_taxon_indices.")
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    train_rows, eval_rows = [], []
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train(); optimizer.zero_grad(set_to_none=True); out = model(targets, sample=True)
        recon = categorical_reconstruction_loss(out["logits_list"], mask, targets)
        kl_phylo = kl_standard_normal(out["mu_phylo"], out["lv_phylo"])
        kl_resid = kl_standard_normal(out["mu_resid"], out["lv_resid"]) if out["mu_resid"] is not None else torch.tensor(0.0, device=device)
        if variant == "standard_vae":
            beta_phylo = ramp_schedule(
                epoch, train_cfg["epochs"], 0.0, loss_cfg["beta_kl_final"],
                loss_cfg["beta_warmup_frac"], loss_cfg["beta_anneal_end_frac"],
            )
            beta_resid = 0.0
            eta_dist = 0.0
            dist_loss = torch.tensor(0.0, device=device)
            loss = recon + beta_phylo * kl_phylo
        else:
            beta_phylo_final = loss_cfg.get("beta_phylo_final", loss_cfg["beta_kl_final"])
            beta_resid_final = loss_cfg.get("beta_resid_final", beta_phylo_final * loss_cfg.get("beta_resid_scale", 1.0))
            beta_phylo = ramp_schedule(epoch, train_cfg["epochs"], 0.0, beta_phylo_final, loss_cfg["beta_warmup_frac"], loss_cfg["beta_anneal_end_frac"])
            beta_resid = ramp_schedule(epoch, train_cfg["epochs"], 0.0, beta_resid_final, loss_cfg["beta_warmup_frac"], loss_cfg["beta_anneal_end_frac"])
            eta_dist = ramp_schedule(epoch, train_cfg["epochs"], loss_cfg["eta_dist_start"], loss_cfg["eta_dist_end"], loss_cfg["dist_warmup_frac"], loss_cfg["dist_anneal_end_frac"])
            z_for_dist = out["mu_phylo"] if loss_cfg["dist_on_mu"] else out["z_phylo"]
            dist_loss = pairwise_dist_loss(z_for_dist.index_select(0, phylo_indices), tree)
            loss = recon + beta_phylo * kl_phylo + beta_resid * kl_resid + eta_dist * dist_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
        loss.backward(); grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"]); optimizer.step()
        train_rows.append({"epoch": epoch, "loss": float(loss.item()), "recon": float(recon.item()), "kl_phylo": float(kl_phylo.item()),
                           "kl_resid": float(kl_resid.item()), "dist_loss": float(dist_loss.item()), "beta_phylo": beta_phylo,
                           "beta_resid": beta_resid, "eta_dist": eta_dist, "grad_norm": float(grad_norm), "lr": float(optimizer.param_groups[0]["lr"])})
        if epoch == 1 or epoch % train_cfg["eval_every"] == 0 or epoch == train_cfg["epochs"]:
            metrics = evaluate_model(model, targets, mask, tree, config, clade_labels, family_labels, phylo_indices); metrics["epoch"] = epoch; eval_rows.append(metrics)
    torch.save(model.state_dict(), out_dir / "final_model.pt")
    train_df, eval_df = pd.DataFrame(train_rows), pd.DataFrame(eval_rows)
    save_histories(out_dir, train_df, eval_df)
    return train_df, eval_df


def run_experiment(bundle: dict, config: dict, output_root: str | Path | None = None, resume: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run each model seed and emit all Notebook output tables and latent CSVs."""
    device = resolve_device(config["training"]["device"])
    root = ensure_dir(output_root or config["paths"]["output_root"])
    experiment_dir = ensure_dir(root / config["experiment_name"]); save_json(experiment_dir / "experiment_config.json", config)
    ymask, soft_targets, tree = bundle["ymask"].bool(), [tensor.float() for tensor in bundle["Y_soft_list"]], bundle["T_leaf"].float()
    phylo_taxon_indices = bundle.get("phylo_taxon_indices", torch.arange(ymask.shape[0], dtype=torch.long))
    metadata = pd.DataFrame({"taxon": bundle["leaf_names"], "clade": bundle.get("clade_labels", ["Unknown"] * ymask.shape[0]), "family": bundle.get("family_labels", ["Unknown"] * ymask.shape[0])})
    all_train, all_eval = [], []
    for seed in config["training"]["model_seeds"]:
        run_dir = ensure_dir(experiment_dir / f"seed{seed}")
        train_path, eval_path, checkpoint_path = run_dir / "train_history.csv", run_dir / "eval_history.csv", run_dir / "final_model.pt"
        if resume and train_path.exists() and eval_path.exists() and checkpoint_path.exists():
            train_df, eval_df = pd.read_csv(train_path), pd.read_csv(eval_path)
            if train_df.empty or eval_df.empty or int(train_df["epoch"].max()) != int(config["training"]["epochs"]):
                raise RuntimeError(f"Incomplete or incompatible prior run at {run_dir}; remove it before resuming.")
            print(f"Resuming: reusing completed seed {seed}.")
        else:
            set_model_seed(int(seed)); save_run_config(run_dir, config, int(seed))
            model = PHYLTER(cardinals=list(map(int, bundle["cardinals"])), **config["model"]).to(device)
            train_df, eval_df = train_one_seed(model, ymask, soft_targets, tree, phylo_taxon_indices, config, run_dir, bundle.get("clade_labels", []), bundle.get("family_labels", []), device)
            save_latent_csvs(model, run_dir / "final_model.pt", soft_targets, metadata, run_dir, "final", device)
        train_df["experiment_name"], train_df["seed"] = config["experiment_name"], int(seed)
        eval_df["experiment_name"], eval_df["seed"], eval_df["run_dir"] = config["experiment_name"], int(seed), str(run_dir)
        save_histories(run_dir, train_df, eval_df)
        all_train.append(train_df); all_eval.append(eval_df)
    train_all = pd.concat(all_train, ignore_index=True) if all_train else pd.DataFrame(); eval_all = pd.concat(all_eval, ignore_index=True) if all_eval else pd.DataFrame()
    train_all.to_csv(root / "train_history_all_experiments.csv", index=False); eval_all.to_csv(root / "eval_history_all_experiments.csv", index=False)
    train_all.to_csv(experiment_dir / "train_history_all_seeds.csv", index=False); eval_all.to_csv(experiment_dir / "eval_history_all_seeds.csv", index=False)
    return train_all, eval_all
