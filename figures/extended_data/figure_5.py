#!/usr/bin/env python3
"""Extended Data Fig. 5: representative-seed fossil-to-extant distance heatmaps."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.config import project_path
from src.latent_figures import (load_figures_data, fossil_distances, fossil_color_assignments,
                                CLADE_ORDER, PLOT_COLORS)
from src.utils import norm_name, save_json


def tree_plot_order(data):
    """Reorder sister branches for display without changing molecular distances."""
    rank={clade:i for i,clade in enumerate(CLADE_ORDER)}
    labels=data.metadata.plot_clade.to_dict()
    def order(node):
        for child in node.clades:
            order(child)
        node.clades.sort(key=lambda child:min(rank.get(labels[norm_name(str(tip.name))],len(rank)) for tip in child.get_terminals()))
    order(data.tree.root)
    return [norm_name(str(tip.name)) for tip in data.tree.get_terminals()]


def draw_upward_tree(ax, tree):
    tips=tree.get_terminals()
    positions={tip:i for i,tip in enumerate(tips)}
    def assign_x(node):
        if node not in positions:positions[node]=float(np.mean([assign_x(child) for child in node.clades]))
        return positions[node]
    assign_x(tree.root)
    depths=tree.depths()
    max_depth=max(depths[tip] for tip in tips)
    y={node:max_depth-depth for node,depth in depths.items()}
    for node in tree.find_clades():
        if node.clades:
            child_x=[positions[child] for child in node.clades]
            ax.plot([min(child_x),max(child_x)],[y[node],y[node]],color="#66717e",lw=.6)
            for child in node.clades:ax.plot([positions[child]]*2,[y[node],y[child]],color="#66717e",lw=.6)
    for tip in tips:
        ax.plot([positions[tip]]*2,[y[tip],-.045*max_depth],color="#9ca3af",lw=.35,ls="--")
    ax.set(xlim=(-.5,len(tips)-.5),ylim=(-.05*max_depth,max_depth*1.03))
    ax.axis("off")


def heatmaps(data, output, stem, use_annotations=False):
    extant=tree_plot_order(data)
    meta=fossil_color_assignments(data)
    fossils=meta.loc[meta.status.eq("Fossil")].sort_values("display_order",kind="stable").index.tolist()
    # The supplied Notebook supplies focal group membership only; the optional
    # annotation table can provide the remaining reference-group colours.
    if not use_annotations:meta.loc[fossils,"plot_group"]=meta.loc[fossils,"fossil_group"]
    extant_colors=[to_rgba(PLOT_COLORS.get(meta.loc[t,"plot_clade"],"#808080")) for t in extant]
    fossil_colors=[to_rgba(PLOT_COLORS.get(meta.loc[t,"plot_group"],"#808080")) for t in fossils]
    fig=plt.figure(figsize=(12,max(11,len(fossils)*.18*2+3)),layout="constrained")
    layout=fig.add_gridspec(2,1)
    for index,(space,title) in enumerate([("full","VAE latent space"),("phylo","PHYLTER phylogenetic latent space")]):
        panel="ab"[index]
        matrix=fossil_distances(data,space,data.seed,fossils,extant)
        matrix.index.name="fossil_taxon"
        matrix.to_csv(output/f"{stem}{panel}_distances.csv")
        sub=layout[index].subgridspec(3,3,height_ratios=[1.6,5,.26],width_ratios=[26,.9,.8],hspace=0,wspace=.08)
        tree_ax=fig.add_subplot(sub[0,0])
        heat_ax=fig.add_subplot(sub[1,0],sharex=tree_ax)
        fossil_ax=fig.add_subplot(sub[1,1],sharey=heat_ax)
        strip_ax=fig.add_subplot(sub[2,0],sharex=tree_ax)
        cbar_ax=fig.add_subplot(sub[1,2])
        draw_upward_tree(tree_ax,data.tree)
        tree_ax.set_title(f"{panel}   {title}",fontsize=11)
        image=heat_ax.imshow(matrix.to_numpy(),aspect="auto",interpolation="nearest",cmap="coolwarm")
        heat_ax.set_xticks([])
        heat_ax.set_yticks(np.arange(len(fossils)))
        heat_ax.set_yticklabels([str(meta.loc[t,"taxon"]).replace('_',' ').capitalize() for t in fossils],fontsize=5.5,fontstyle="italic")
        heat_ax.tick_params(axis="y",length=0,pad=2)
        heat_ax.set_ylabel("Fossil OTUs")
        fossil_ax.imshow(np.array(fossil_colors)[:,None,:],aspect="auto",interpolation="nearest")
        fossil_ax.axis("off")
        strip_ax.imshow(np.array(extant_colors)[None,:,:],aspect="auto",interpolation="nearest")
        strip_ax.set_xticks([])
        strip_ax.set_yticks([])
        strip_ax.set_xlabel("Extant taxa")
        for ax in (heat_ax,strip_ax):
            for spine in ax.spines.values():spine.set_visible(False)
        fig.colorbar(image,cax=cbar_ax,label="Latent Euclidean distance")
    groups=list(dict.fromkeys([*meta.loc[extant,"plot_clade"],*meta.loc[fossils,"plot_group"]]))
    fig.legend(handles=[Patch(facecolor=PLOT_COLORS.get(g,"#808080"),label=g.replace('_',' ').capitalize()) for g in groups],loc="outside lower center",ncol=5,fontsize=8,frameon=False)
    meta.loc[fossils+extant,["taxon","status","plot_clade","plot_group","display_order"]].to_csv(output/f"{stem}_taxon_order_and_colors.csv")
    save_json(output / f"{stem}_settings.json", {"seed": data.seed, "distance": "raw Euclidean", "spaces": ["full", "phylo"], "seed_aggregation": "none"})
    for extension in ("svg","pdf","png"):
        fig.savefig(output/f"{stem}.{extension}",dpi=400,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["rea","sea"],default="rea")
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--annotations",type=Path)
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    data=load_figures_data(args.dataset,args.config,args.annotations)
    heatmaps(data,args.output_dir,"extended_data_figure_5" if args.dataset=="rea" else "extended_data_figure_6",bool(args.annotations or data.spec.get("fossil_annotations")))


if __name__=="__main__":main()
