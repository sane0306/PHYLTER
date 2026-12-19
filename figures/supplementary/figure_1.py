#!/usr/bin/env python3
"""Supplementary Fig. 1: extant-mean maximum Hellinger by original character number."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.config import project_path
from src.latent_figures import load_figures_data


def render(config,output):
    fig,axes=plt.subplots(2,1,figsize=(13,5.2),layout="constrained")
    for ax,dataset,panel in zip(axes,["rea","sea"],"ab"):
        data=load_figures_data(dataset,config)
        settings=data.configs["phylo"]
        path=project_path(settings["paths"]["output_root"])/settings["experiment_name"]/f"seed{data.seed}"/"decoder_traversal"/"extant_mean"
        response=pd.read_csv(path/"character_hellinger.csv")
        probs=pd.read_csv(path/"state_probabilities.csv")
        response["character_number"]=response.trait.str.extract(r"(\d+)$").astype(int)
        probs["character_number"]=probs.trait.str.extract(r"(\d+)$").astype(int)
        dims=[f"phylo_dim{i}" for i in range(int(settings["model"]["phylo_dim"]))]+[f"resid_dim{i}" for i in range(int(settings["model"]["latent_dim"])-int(settings["model"]["phylo_dim"]))]
        matrix=response.pivot(index="dimension",columns="character_number",values="hellinger").reindex(index=dims,columns=sorted(response.character_number.unique()))
        if len(dims)!=len(matrix.index) or matrix.isna().any().any():raise ValueError("Incomplete supplementary Hellinger matrix.")
        im=ax.imshow(matrix.to_numpy(),cmap="Blues",aspect="auto",interpolation="nearest",vmin=0,vmax=1)
        ax.set_yticks(range(len(dims)),[f"P{i+1}" if i<6 else f"R{i-5}" for i in range(len(dims))])
        ax.axhline(5.5,color="white",lw=1)
        ticks=[0,*range(49,len(matrix.columns),50)]
        ax.set_xticks(ticks,[str(matrix.columns[i]) for i in ticks])
        ax.set(xlabel="Original matrix character number",title=f"{panel}   {dataset.upper()}")
        matrix.to_csv(output/f"supplementary_figure_1{panel}_hellinger_matrix.csv")
        probs.to_csv(output/f"supplementary_figure_1{panel}_state_probabilities.csv",index=False)
        keys = ["dimension", "trait", "sigma_offset"]
        maxima = probs.groupby(keys).probability.transform("max")
        best = probs.loc[np.isclose(probs.probability, maxima, rtol=0, atol=1e-8)].copy()
        best.to_csv(output/f"supplementary_figure_1{panel}_most_probable_states.csv",index=False)
    fig.colorbar(im,ax=axes.tolist(),label="Maximum pairwise Hellinger distance",fraction=.025,pad=.02)
    for ext in ("svg","pdf","png"):fig.savefig(output/f"supplementary_figure_1.{ext}",dpi=400)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/supplementary"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    render(args.config,args.output_dir)


if __name__=="__main__":main()
