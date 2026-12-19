#!/usr/bin/env python3
"""Extended Data Fig. 2b,c: ten-seed full-dataset learning trajectories."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.config import project_path
from src.latent_figures import load_figures_data


def history(data,space):
    config=data.configs[space]
    root=project_path(config["paths"]["output_root"])/config["experiment_name"]
    frame=pd.read_csv(root/"eval_history_all_seeds.csv")
    expected=set(data.seeds)
    if set(frame.seed)!=expected or frame.duplicated(["seed","epoch"]).any():
        raise ValueError(f"Incomplete or duplicated learning histories in {root}.")
    epochs = {1, int(config["training"]["epochs"]), *range(int(config["training"]["eval_every"]), int(config["training"]["epochs"])+1, int(config["training"]["eval_every"]))}
    if set(frame.epoch) != epochs or not frame.groupby("epoch").seed.nunique().eq(len(expected)).all():
        raise ValueError(f"Not every epoch contains all seeds in {root}.")
    return frame


def draw(ax, frame, metric, label, color):
    summary=frame.groupby("epoch")[metric].agg(["mean","std"]).reset_index()
    ax.plot(summary.epoch,summary["mean"],color=color,label=label,lw=1.5)
    ax.fill_between(summary.epoch.to_numpy(),(summary["mean"]-summary["std"]).to_numpy(),
                    (summary["mean"]+summary["std"]).to_numpy(),color=color,alpha=.18,linewidth=0)
    summary["metric"]=metric
    summary["model"]=label
    return summary


def render(data,dataset,output):
    phylter,vae=history(data,"phylo"),history(data,"full")
    fig,axes=plt.subplots(1,2,figsize=(8,3),layout="constrained")
    tables=[draw(axes[0],vae,"recon_accuracy","VAE","#009E73"),draw(axes[0],phylter,"recon_accuracy","PHYLTER","#E36B54"),
            draw(axes[1],vae,"rho_full","VAE","#009E73"),draw(axes[1],phylter,"rho_phylo","PHYLTER: phylogenetic","#E59A69"),
            draw(axes[1],phylter,"rho_resid","PHYLTER: residual","#4C78B8")]
    for ax,y in zip(axes,["Reconstruction accuracy","Spearman correlation"]):
        ax.set(xlabel="Epoch",ylabel=y)
        ax.legend(frameon=False,fontsize=7,loc="best")
    panel="b" if dataset=="rea" else "c"
    fig.suptitle(f"{panel}   "+("Reeder et al. (2015)" if dataset=="rea" else "Simões et al. (2026)"))
    pd.concat(tables,ignore_index=True).to_csv(output/f"extended_data_figure_2{panel}_learning_summary.csv",index=False)
    for ext in ("svg","pdf","png"):fig.savefig(output/f"extended_data_figure_2{panel}.{ext}",dpi=400)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["rea","sea","both"],default="both")
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for dataset in ("rea","sea") if args.dataset=="both" else (args.dataset,):render(load_figures_data(dataset,args.config),dataset,args.output_dir)


if __name__=="__main__":main()
