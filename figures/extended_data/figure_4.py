#!/usr/bin/env python3
"""Extended Data Fig. 4: Scleroglossa and Toxicofera observed-state responses."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.character_analysis import load_character_model, observed_state_responses
from src.config import project_path
from src.latent_figures import load_figures_data

GAUTHIER=[39,83,114,205,250,305,455,507,555]
REEDER=[360,470,500,501,508,619]
GROUPS=["neosphenodontia","iguania","anguimorpha","serpentes"]


def render(data,output):
    model,bundle,mu=load_character_model(data)
    taxa=data.metadata.index[data.metadata.status.eq("Extant") & data.metadata.plot_clade.isin(GROUPS)].tolist()
    chars=GAUTHIER+REEDER
    raw=observed_state_responses(model,bundle,mu,taxa,[c-1 for c in chars])
    raw["clade"]=raw.taxon.map(data.metadata.plot_clade)
    raw["study"]=np.where(raw.character_number.isin(GAUTHIER),"Gauthier 2012","Reeder 2015")
    raw["abs_delta"]=raw.delta_probability.abs()
    signed=raw.groupby(["character_number","dimension","clade"]).delta_probability.mean()
    absolute=raw.groupby(["character_number","dimension","clade"]).abs_delta.mean()
    dims=list(range(1,mu.shape[1]+1))
    rows=[]
    for character in chars:
        groups=GROUPS[:2] if character in GAUTHIER else GROUPS[1:]
        for dim in dims:
            values=[absolute.get((character,dim,group),np.nan) for group in groups]
            valid=[v for v in values if np.isfinite(v)]
            rows.append({"character":character,"dimension":dim,"mean_absolute_delta":np.mean(valid) if valid else np.nan})
    magnitude=pd.DataFrame(rows)
    matrix=magnitude.pivot(index="character",columns="dimension",values="mean_absolute_delta").reindex(index=chars,columns=dims)
    fig=plt.figure(figsize=(14,7.4),layout="constrained")
    grid=fig.add_gridspec(2,5,height_ratios=[1,3.1])
    heat_axes = []
    images = []
    for col,group in enumerate(["magnitude",*GROUPS]):
        top=fig.add_subplot(grid[0,col])
        heat=fig.add_subplot(grid[1,col])
        values=matrix if group=="magnitude" else signed.xs(group,level="clade").unstack().reindex(index=chars,columns=dims)
        for numbers,color,label in [(GAUTHIER,"#3274ad","Gauthier"),(REEDER,"#da8b35","Reeder")]:
            top.plot(dims,values.loc[numbers].mean(axis=0),"o-",ms=3,lw=1,color=color,label=label)
        top.axhline(0,color=".65",lw=.6)
        top.axvline(6.5,color=".6",lw=.6)
        top.set(xticks=dims,xticklabels=[1,2,3,4,5,6,1,2])
        top.set_xlabel("Dimension")
        top.set_ylabel("Mean |ΔP|" if group=="magnitude" else "Mean ΔP")
        top.set_ylim((0,.5) if group=="magnitude" else (-.6,.6))
        top.set_title("a  Response magnitude" if col==0 else ("b  Direction of observed-state response" if col==1 else ""),loc="left",fontsize=9)
        cmap=plt.get_cmap("Blues" if group=="magnitude" else "RdBu_r").copy()
        cmap.set_bad("#dddddd")
        image=heat.imshow(values.to_numpy(),aspect="auto",interpolation="nearest",cmap=cmap,vmin=0 if col==0 else -.6,vmax=.5 if col==0 else .6)
        heat.axhline(len(GAUTHIER)-.5,color=".35",lw=.8)
        heat.axvline(5.5,color=".35",lw=.8)
        heat.set_xticks(np.arange(8),[1,2,3,4,5,6,1,2])
        heat.set_yticks(np.arange(len(chars)),chars)
        heat.set_title("Mean response" if col==0 else group.capitalize(),fontsize=9)
        heat_axes.append(heat)
        images.append(image)
        if col==0:top.legend(frameon=False,fontsize=7)
    fig.colorbar(images[0],ax=heat_axes[0],orientation="horizontal",fraction=.05,pad=.10,label="Mean |ΔP|")
    fig.colorbar(images[1],ax=heat_axes[1:],orientation="horizontal",fraction=.05,pad=.10,label="Mean ΔP")
    raw.to_csv(output/"extended_data_figure_4_taxonwise_responses.csv",index=False)
    magnitude.to_csv(output/"extended_data_figure_4_magnitude.csv",index=False)
    signed.rename("mean_delta").reset_index().to_csv(output/"extended_data_figure_4_signed_means.csv",index=False)
    for ext in ("svg","pdf","png"):fig.savefig(output/f"extended_data_figure_4.{ext}",dpi=400)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    render(load_figures_data("rea",args.config),args.output_dir)


if __name__=="__main__":main()
