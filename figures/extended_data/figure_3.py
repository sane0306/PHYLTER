#!/usr/bin/env python3
"""Latent-space panels for Extended Data Fig. 3 (SEA) and Main Fig. 3 (REA)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import project_path
from src.latent_analysis import CLADE_COLORS, umap_coordinates
from src.latent_figures import (load_figures_data, fossil_color_assignments, fossil_distances,
                                ordered_extant, CLADE_ORDER, PLOT_COLORS)
from src.utils import norm_name


def save(fig, output, stem):
    for extension in ("svg", "pdf", "png"):
        fig.savefig(output / f"{stem}.{extension}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def draw_umaps(data, output, stem, use_annotations=False):
    meta = fossil_color_assignments(data)
    if not use_annotations:
        # The supplied UMAP Notebook draws fossils as black triangles.
        meta.loc[meta.status.eq("Fossil"), "plot_group"] = "fossil"
    colors = {**PLOT_COLORS, "fossil": "#202020", "unknown": "#808080"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    all_rows = []
    for panel, ax, space, title in [("a",axes[0],"full","VAE"),("b",axes[1],"phylo","PHYLTER phylogenetic latent space")]:
        latent = data.latent(space,data.seed)
        fit_mask = meta.status.eq("Extant").to_numpy() if data.spec.get("umap_standardization") == "extant" else None
        coords = umap_coordinates(latent.to_numpy(),fit_mask=fit_mask)
        frame = meta.copy()
        frame[["UMAP1","UMAP2"]] = coords
        frame["space"] = space
        frame["seed"] = data.seed
        all_rows.append(frame.reset_index())
        for group in frame.plot_group.unique():
            group_rows = frame.loc[frame.plot_group.eq(group)]
            color = colors.get(group,"#808080")
            hull_rows = group_rows if use_annotations else group_rows.loc[group_rows.status.eq("Extant")]
            points = hull_rows[["UMAP1","UMAP2"]].to_numpy()
            if group not in {"other_fossils","fossil","unknown"} and len(np.unique(points,axis=0)) >= 3:
                try:
                    poly= points[ConvexHull(points).vertices]
                    ax.fill(poly[:,0],poly[:,1],color=color,alpha=.18,linewidth=0,zorder=1)
                except QhullError:
                    pass
            for status, marker in [("Extant","o"),("Fossil","^")]:
                sub=group_rows.loc[group_rows.status.eq(status)]
                if not sub.empty:
                    ax.scatter(sub.UMAP1,sub.UMAP2,c=color,marker=marker,s=30,linewidth=0,alpha=.9,zorder=3)
        selected=frame.loc[frame.status.eq("Fossil") & (frame.label if use_annotations else frame.index.isin(data.spec.get("umap_labels", data.spec.get("mosasauria",[]))))]
        texts=[ax.text(row.UMAP1,row.UMAP2,str(row.taxon).replace('_',' ').capitalize(),fontsize=6,fontstyle="italic") for row in selected.itertuples()]
        if texts:
            try:
                from adjustText import adjust_text
                adjust_text(texts,ax=ax,arrowprops={"arrowstyle":"-","lw":.35,"color":".5"})
            except ImportError:
                pass
        ax.set(title=title,xlabel="UMAP component 1",ylabel="UMAP component 2")
        ax.text(-.06,1.02,panel,transform=ax.transAxes,fontweight="bold",fontsize=12)
    handles=[Line2D([],[],marker="s",linestyle="none",color=colors.get(group,"#808080"),label=group.replace('_',' ').capitalize()) for group in [*CLADE_ORDER,*[g for g in meta.plot_group.unique() if g not in CLADE_ORDER]] if group in set(meta.plot_group)]
    handles += [Line2D([],[],marker=marker,linestyle="none",color="black",label=status) for status,marker in [("Extant","o"),("Fossil","^")]]
    axes[0].legend(handles=handles,fontsize=7,frameon=False,loc="best",ncol=2)
    pd.concat(all_rows,ignore_index=True).to_csv(output/f"{stem}_ab_umap_coordinates.csv",index=False)
    save(fig,output,f"{stem}_ab")


def draw_density(data, output, stem):
    # The supplied atlas displays extant-centred coordinates in units of sample SD.
    raw=data.latent("phylo",data.seed)
    extant=raw.loc[data.extant]
    mean=extant.mean()
    sd=extant.std(ddof=1)
    if (sd<=0).any():raise ValueError("A representative latent dimension has zero extant standard deviation.")
    coords=(raw-mean)/sd
    table = data.metadata.join(coords)
    table["seed"] = data.seed
    table.to_csv(output / f"{stem}_c_coordinates.csv")
    pd.DataFrame({"extant_mean":mean,"extant_sd":sd}).to_csv(output/f"{stem}_c_scales.csv")
    fig,axes=plt.subplots(len(coords.columns),1,figsize=(8.7,9.2),sharex=True,layout="constrained")
    grid = np.linspace(-3.5, 3.5, 401)
    mosasauria=[norm_name(name) for name in data.spec.get("mosasauria",[])]
    density_rows=[]
    for index,(ax,dim) in enumerate(zip(axes,coords.columns),1):
        groups={clade:coords.loc[data.metadata.index[data.metadata.status.eq("Extant") & data.metadata.plot_clade.eq(clade)],dim].to_numpy() for clade in CLADE_ORDER}
        if mosasauria: groups["mosasauria"]=coords.loc[mosasauria,dim].to_numpy()
        for group,values in groups.items():
            color=PLOT_COLORS[group]
            if len(values)>=3 and np.ptp(values)>1e-10:
                density=gaussian_kde(values)(grid)
                ax.plot(grid,density,c=color,lw=1.2)
                ax.fill_between(grid,0,density,color=color,alpha=.16)
                density_rows.append(pd.DataFrame({"dimension":dim,"group":group,"coordinate":grid,"density":density}))
            elif len(values):
                ax.scatter(values,np.zeros(len(values)),c=color,s=18,edgecolor="#777777",linewidth=.4,clip_on=False,zorder=4)
        ax.axvline(0,color=".55",ls="--",lw=.7)
        ax.set_ylim(bottom=0)
        ax.set_yticks([])
        ax.set_ylabel(f"dimension {index}",rotation=0,ha="right",va="center",fontsize=8)
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].text(-0.19, 1.04, "c", transform=axes[0].transAxes, fontweight="bold", fontsize=12)
    axes[-1].set_xlabel("Coordinate (extant mean = 0; SD = 1)")
    handles=[Line2D([],[],color=PLOT_COLORS[group],label=group.capitalize()) for group in [*CLADE_ORDER,"mosasauria"]]
    axes[-1].legend(handles=handles,ncol=4,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.32),frameon=False)
    if density_rows:pd.concat(density_rows,ignore_index=True).to_csv(output/f"{stem}_c_density.csv",index=False)
    save(fig,output,f"{stem}_c")


def draw_mosasauria_profiles(data, output, stem):
    # Caption: median over model seeds for each individual fossil/extant pair,
    # then median and range over the focal fossils at each extant taxon.
    fossils=[norm_name(name) for name in data.spec["mosasauria"]]
    extant=ordered_extant(data)
    x=np.arange(len(extant))
    clades=data.metadata.loc[extant,"plot_clade"].to_numpy()
    fig,axes=plt.subplots(2,1,figsize=(9,6.8),sharex=True,layout="constrained")
    profiles=[]
    seed_rows=[]
    for ax,space,title in [(axes[0],"phylo","PHYLTER phylogenetic component"),(axes[1],"full","VAE")]:
        matrices=[]
        for seed in data.seeds:
            matrix=fossil_distances(data,space,seed,fossils,extant)
            matrices.append(matrix.to_numpy())
            result=matrix.rename_axis("fossil").reset_index().melt(id_vars="fossil",var_name="extant_taxon",value_name="distance")
            result["space"]=space
            result["seed"]=seed
            seed_rows.append(result)
        curves=np.median(np.stack(matrices),axis=0)
        for group_index, group in enumerate(dict.fromkeys(clades)):
            where = np.flatnonzero(clades == group)
            a, b = where[0], where[-1]
            ax.axvspan(a - .5, b + .5, color=CLADE_COLORS.get(group, "#888888"), alpha=.11)
            if group != "neosphenodontia":
                label_y = 1.015 + .045 * (group_index % 2)
                ax.text((a + b) / 2, label_y, group.capitalize(), ha="center", va="bottom",
                        fontsize=7, transform=ax.get_xaxis_transform())
        for curve in curves:ax.plot(x,curve,color="#81b3ec",lw=.7,alpha=.8)
        lower,upper=curves.min(axis=0),curves.max(axis=0)
        middle=np.median(curves,axis=0)
        ax.fill_between(x,lower,upper,color="#93c5fd",alpha=.27,linewidth=0)
        ax.plot(x,middle,color="#1e63a5",lw=1.5)
        ax.set(ylabel="Latent Euclidean distance", xlim=(-.5, len(x)-.5))
        ax.set_title(title, pad=26)
        ax.set_xticks([])
        table=pd.DataFrame(curves.T,index=extant,columns=fossils)
        table.index.name="extant_taxon"
        table["clade"]=clades
        table["median"]=middle
        table["minimum"]=lower
        table["maximum"]=upper
        table["space"]=space
        profiles.append(table.reset_index())
    axes[0].text(-0.12, 1.16, "d", transform=axes[0].transAxes, fontweight="bold", fontsize=12)
    axes[-1].set_xlabel("Extant taxa")
    axes[0].legend(handles=[Line2D([],[],color="#81b3ec",label="Individual fossil"),Patch(facecolor="#93c5fd",alpha=.3,label=f"Range across {len(fossils)} fossils"),Line2D([],[],color="#1e63a5",label=f"Median across {len(fossils)} fossils")],fontsize=7,frameon=False,loc="best")
    pd.concat(seed_rows,ignore_index=True).to_csv(output/f"{stem}_d_distances_by_seed.csv",index=False)
    pd.concat(profiles,ignore_index=True).to_csv(output/f"{stem}_d_profiles.csv",index=False)
    save(fig,output,f"{stem}_d")


def main(default_dataset="sea"):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["rea","sea"],default=default_dataset)
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--annotations",type=Path,help="Optional fossil annotation table for reference-group colours and labels.")
    parser.add_argument("--panels",nargs="+",choices=["ab","c","d"],default=["ab","c","d"] if default_dataset=="sea" else ["c","d"])
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    stem="extended_data_figure_3" if args.dataset=="sea" else "figure_3"
    output=args.output_dir or project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures")/("extended_data" if args.dataset=="sea" else "main")
    output.mkdir(parents=True,exist_ok=True)
    data=load_figures_data(args.dataset,args.config,args.annotations)
    if "ab" in args.panels:draw_umaps(data,output,stem,use_annotations=bool(args.annotations or data.spec.get("fossil_annotations")))
    if "c" in args.panels:draw_density(data,output,stem)
    if "d" in args.panels:draw_mosasauria_profiles(data,output,stem)


if __name__=="__main__":main()
