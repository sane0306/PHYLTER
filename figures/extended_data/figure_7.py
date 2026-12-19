#!/usr/bin/env python3
"""Extended Data Fig. 7: residual shared-state responses without historical overlays."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.character_analysis import load_character_model, residual_shared_responses, taxon_indices
from src.config import project_path
from src.latent_figures import load_figures_data, PLOT_COLORS
from src.utils import norm_name

STATE_COLORS={0:"#2878B5",1:"#E67E22",2:"#3B9D69",3:"#B54DA4",4:"#8A633D",5:"#777777"}
GROUP_COLORS={"Mosasauria":PLOT_COLORS["mosasauria"], "Serpentes":PLOT_COLORS["serpentes"], "Anguimorpha":PLOT_COLORS["anguimorpha"]}


def results(data,dataset,minimum_q,minimum_delta):
    model,bundle,mu=load_character_model(data)
    annotation=pd.read_csv(project_path("configs/bodyform_taxon_annotations.csv"))
    ann=annotation.loc[annotation.dataset.str.lower().eq(dataset)]
    groups={"Mosasauria":[norm_name(name) for name in data.spec["mosasauria"]],
            "Serpentes":ann.loc[ann.plot_group.eq("Serpentes"),"taxon_key"].tolist()}
    axis=model.phylo_dim+(0 if dataset=="rea" else 1)
    orientation=1 if dataset=="rea" else -1
    all_states,curves,coordinates,points=residual_shared_responses(model,bundle,mu,groups,axis,orientation)
    eligible=all_states.loc[all_states.shared_probability.ge(minimum_q)&all_states.delta.ge(minimum_delta)]
    if dataset=="rea":
        eligible=eligible.loc[eligible.mosasauria_observed_frequency.ge(.5)&eligible.serpentes_observed_frequency.ge(.5)]
    chosen=eligible.sort_values("delta",ascending=False).head(7 if dataset=="rea" else 8)
    extant=mu[taxon_indices(bundle,data.extant)]
    center=extant[:,axis].mean()
    sd=extant[:,axis].std(unbiased=True)
    ang=data.metadata.loc[data.metadata.status.eq("Extant") & data.metadata.plot_clade.eq("anguimorpha")]
    coordinates["Anguimorpha"]=((mu[taxon_indices(bundle,ang.index),axis]-center)/sd*orientation).cpu().tolist()
    varanoid=ang.loc[ang.family.isin(["varanidae","lanthanotidae","helodermatidae"])]
    coordinates["Varanoidea"]=((mu[taxon_indices(bundle,varanoid.index),axis]-center)/sd*orientation).cpu().tolist()
    return all_states,chosen,curves,coordinates,points


def render(config,output,minimum_q,minimum_delta):
    fig=plt.figure(figsize=(14,12))
    layout=fig.add_gridspec(7,4,height_ratios=[1,1,1,1,1,1,1],
                            left=.07,right=.98,bottom=.075,top=.97,hspace=.75,wspace=.3)
    for index,dataset in enumerate(("rea","sea")):
        data=load_figures_data(dataset,config)
        states,chosen,curves,coordinates,points=results(data,dataset,minimum_q,minimum_delta)
        selected=set(chosen.character)
        name=dataset.upper()
        states.to_csv(output/f"extended_data_figure_7_{dataset}_all_character_responses.csv",index=False)
        chosen.to_csv(output/f"extended_data_figure_7_{dataset}_selected_states.csv",index=False)
        curves.loc[curves.character.isin(selected)].to_csv(output/f"extended_data_figure_7_{dataset}_traversals.csv",index=False)
        points.loc[points.character.isin(selected)].to_csv(output/f"extended_data_figure_7_{dataset}_taxon_predictions.csv",index=False)
        ax=fig.add_subplot(layout[index,:])
        ax.bar(states.character,states.delta,width=.85,color="#aab4be",linewidth=0)
        ax.axhline(0,color=".4",lw=.6)
        ax.scatter(chosen.character,chosen.delta,s=18,facecolor="white",edgecolor="#334c5e",linewidth=.8,zorder=3)
        ax.set(title=f"{'ab'[index]}  {name}: Residual dimension {index+1}",xlabel="Original matrix character number",ylabel="Probability change (ΔQ)")
        start_col = 2*index
        density = fig.add_subplot(layout[2,start_col:start_col+2])
        plots = [fig.add_subplot(layout[row,col]) for row in range(3,7) for col in range(start_col,start_col+2)]
        ranges={group:(min(coordinates[group]),max(coordinates[group])) for group in ("Mosasauria","Serpentes")}
        lo=max(r[0] for r in ranges.values())
        hi=min(r[1] for r in ranges.values())
        def bands(axis):
            for group,(left,right) in ranges.items():axis.axvspan(left,right,color=GROUP_COLORS[group],alpha=.12,lw=0)
            if hi>lo:axis.axvspan(lo,hi,color="#b5a483",alpha=.24,lw=0)
            axis.axvline(0,color=".55",ls="--",lw=.6)
            axis.set_xlim(-3,3)
        bands(density)
        grid=np.linspace(-3,3,321)
        for group,color in GROUP_COLORS.items():
            values=coordinates[group]
            if len(values)>1 and np.ptp(values)>0:
                kde=gaussian_kde(values)(grid)
                density.plot(grid,kde,color=color,lw=1.2)
                density.fill_between(grid,0,kde,color=color,alpha=.15)
        density.scatter(coordinates["Varanoidea"],np.zeros(len(coordinates["Varanoidea"])),s=10,c="#009e73",zorder=4)
        density.set(title=f"{'cd'[index]}  {name}: shared residual region",ylabel="Density",xlabel="Latent coordinate (SD)")
        if not len(chosen):plots[0].text(.5,.5,"No characters meet the selection criteria",transform=plots[0].transAxes,ha="center",fontsize=8)
        for plot,row in zip(plots,chosen.itertuples()):
            bands(plot)
            for state,series in curves.loc[curves.character.eq(row.character)].groupby("state"):
                plot.plot(series.coordinate,series.probability,color=STATE_COLORS.get(state,"#888888"),lw=.9)
            for group in ("Mosasauria","Serpentes"):
                observations=points.loc[points.character.eq(row.character)&points.group.eq(group)]
                plot.scatter(observations.coordinate,observations.probability,s=7,c=GROUP_COLORS[group],alpha=.6,zorder=4)
            plot.scatter(0,row.baseline_probability,s=18,facecolor="white",edgecolor=STATE_COLORS.get(row.state,"#888888"),linewidth=.7,zorder=5)
            plot.set(title=f"Ch. {row.character} [{row.state}]",ylim=(0,1.03),xticks=[-3,0,3],yticks=[0,.5,1])
            plot.tick_params(labelsize=7)
        for plot in plots[max(1,len(chosen)):]:plot.axis("off")
        density.legend(handles=[Line2D([],[],color=color,label=group) for group,color in GROUP_COLORS.items()]+[Line2D([],[],marker="o",linestyle="none",color="#009e73",label="Varanoidea")],fontsize=6,frameon=False,ncol=2)
    fig.legend(handles=[Line2D([],[],color=color,label=f"State {state}") for state,color in STATE_COLORS.items()],loc="lower center",bbox_to_anchor=(.5,.012),ncol=6,fontsize=8,frameon=False)
    for ext in ("svg","pdf","png"):fig.savefig(output/f"extended_data_figure_7.{ext}",dpi=400)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    parser.add_argument("--minimum-shared-probability",type=float,default=.75)
    parser.add_argument("--minimum-change",type=float,default=.15)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    render(args.config,args.output_dir,args.minimum_shared_probability,args.minimum_change)


if __name__=="__main__":main()
