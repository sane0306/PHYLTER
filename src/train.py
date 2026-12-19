"""Training orchestration for the manuscript models using full batches."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.optim as optim

from .evaluate import evaluate_model
from .export import save_histories, save_latent_csvs, save_run_config
from .losses import objective_terms, ramp_schedule
from .variants import build_variant
from .seed import set_model_seed
from .utils import ensure_dir, load_json, save_json


def resolve_device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else "cpu" if value == "auto" else value)


def train_one_seed(model, ymask, soft_targets, tree_leaf, phylo_taxon_indices, config: dict,
                   out_dir: str | Path, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train either manuscript model using the same full-batch objective as CV."""
    out_dir = ensure_dir(out_dir)
    train_cfg, loss_cfg = config["training"], config["loss"]
    variant = config.get("variant", "phylter")
    mask, targets, tree = ymask.to(device), [tensor.to(device) for tensor in soft_targets], tree_leaf.to(device)
    phylo_indices = torch.as_tensor(phylo_taxon_indices, dtype=torch.long, device=device)
    if tree.shape != (len(phylo_indices), len(phylo_indices)):
        raise ValueError("T_leaf shape must match the number of phylo_taxon_indices.")
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    train_rows, eval_rows = [], []
    epochs = int(train_cfg["epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(targets, sample=True)
        eta = 0.0 if variant == "standard_vae" else ramp_schedule(epoch, epochs, loss_cfg["eta_dist_start"], loss_cfg["eta_dist_end"], loss_cfg["dist_warmup_frac"], loss_cfg["dist_anneal_end_frac"])
        terms = objective_terms(out, mask, targets, tree, variant, loss_cfg, eta, epoch, epochs, phylo_indices)
        loss = terms["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()
        row = {key: float(value.item()) if isinstance(value, torch.Tensor) else float(value) for key, value in terms.items()}
        row["eta_dist"] = row.pop("eta")
        train_rows.append({"epoch": epoch, **row, "lr": float(optimizer.param_groups[0]["lr"])})
        if epoch == 1 or epoch % train_cfg["eval_every"] == 0 or epoch == epochs:
            metrics = evaluate_model(model, targets, mask, tree, config, phylo_indices)
            eval_rows.append({"epoch": epoch, **metrics})
    torch.save(model.state_dict(), out_dir / "final_model.pt")
    train_df, eval_df = pd.DataFrame(train_rows), pd.DataFrame(eval_rows)
    save_histories(out_dir, train_df, eval_df)
    return train_df, eval_df


def run_experiment(bundle: dict, config: dict, output_root: str | Path | None = None, resume: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run each model seed and emit all Notebook output tables and latent CSVs."""
    device = resolve_device(config["training"]["device"])
    root = ensure_dir(output_root or config["paths"]["output_root"])
    experiment_dir = ensure_dir(root / config["experiment_name"])
    ymask, soft_targets, tree = bundle["ymask"].bool(), [tensor.float() for tensor in bundle["Y_soft_list"]], bundle["T_leaf"].float()
    phylo_taxon_indices = bundle.get("phylo_taxon_indices", torch.arange(ymask.shape[0], dtype=torch.long))
    metadata = pd.DataFrame({"taxon": bundle["leaf_names"], "clade": bundle.get("clade_labels", ["Unknown"] * ymask.shape[0]), "family": bundle.get("family_labels", ["Unknown"] * ymask.shape[0])})
    all_train, all_eval = [], []
    for seed in config["training"]["model_seeds"]:
        run_dir = ensure_dir(experiment_dir / f"seed{seed}")
        train_path, eval_path, checkpoint_path = run_dir / "train_history.csv", run_dir / "eval_history.csv", run_dir / "final_model.pt"
        if resume and train_path.exists() and eval_path.exists() and checkpoint_path.exists():
            saved_config = load_json(run_dir / "run_config.json")
            for section in ("model", "loss", "variant"):
                if saved_config.get(section) != config.get(section):
                    raise RuntimeError(f"Incompatible {section} in prior run {run_dir}; use a new output root.")
            for key in ("epochs", "lr", "weight_decay", "grad_clip"):
                if saved_config["training"][key] != config["training"][key]:
                    raise RuntimeError(f"Incompatible training.{key} in prior run {run_dir}; use a new output root.")
            train_df, eval_df = pd.read_csv(train_path), pd.read_csv(eval_path)
            if train_df.empty or eval_df.empty or int(train_df["epoch"].max()) != int(config["training"]["epochs"]):
                raise RuntimeError(f"Incomplete or incompatible prior run at {run_dir}; remove it before resuming.")
            print(f"Resuming: reusing completed seed {seed}.")
        else:
            set_model_seed(int(seed)); save_run_config(run_dir, config, int(seed))
            model = build_variant(config.get("variant", "phylter"), list(map(int, bundle["cardinals"])), config["model"]).to(device)
            train_df, eval_df = train_one_seed(model, ymask, soft_targets, tree, phylo_taxon_indices, config, run_dir, device)
            save_latent_csvs(model, run_dir / "final_model.pt", soft_targets, metadata, run_dir, "final", device)
        train_df["experiment_name"], train_df["seed"] = config["experiment_name"], int(seed)
        eval_df["experiment_name"], eval_df["seed"], eval_df["run_dir"] = config["experiment_name"], int(seed), str(run_dir)
        save_histories(run_dir, train_df, eval_df)
        all_train.append(train_df); all_eval.append(eval_df)
    train_all = pd.concat(all_train, ignore_index=True) if all_train else pd.DataFrame(); eval_all = pd.concat(all_eval, ignore_index=True) if all_eval else pd.DataFrame()
    save_json(experiment_dir / "experiment_config.json", config)
    train_all.to_csv(root / "train_history_all_experiments.csv", index=False); eval_all.to_csv(root / "eval_history_all_experiments.csv", index=False)
    train_all.to_csv(experiment_dir / "train_history_all_seeds.csv", index=False); eval_all.to_csv(experiment_dir / "eval_history_all_seeds.csv", index=False)
    return train_all, eval_all
