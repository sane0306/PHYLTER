#!/usr/bin/env python3
"""Main Fig. 5: clade distributions in selected PHYLTER residual dimensions."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.config import project_path
from src.latent_figures import load_figures_data, PLOT_COLORS
from src.utils import norm_name

ORDER=["neosphenodontia","gekkota","dibamia","scincoidea","lacertoidea","anguimorpha","iguania","serpentes","mosasauria","other_fossils"]


def render(config,output):
    annotation=pd.read_csv(project_path("configs/bodyform_taxon_annotations.csv"))
    fig,axes=plt.subplots(2,1,figsize=(11,7.7),layout="constrained")
    tables=[]
    summaries=[]
    for ax,dataset,axis,orientation in [(axes[0],"rea",0,1),(axes[1],"sea",1,-1)]:
        data=load_figures_data(dataset,config)
        raw=data.latent("resid",data.seed).iloc[:,axis]
        mean=raw.loc[data.extant].mean()
        sd=raw.loc[data.extant].std(ddof=1)
        if not sd>0:raise ValueError(f"Zero residual SD for {dataset}.")
        table=data.metadata.copy()
        table["coordinate"]=(raw-mean)/sd*orientation
        table["group"]=table.plot_clade
        table.loc[table.status.eq("Fossil"),"group"]="other_fossils"
        mos=[norm_name(x) for x in data.spec["mosasauria"]]
        table.loc[mos,"group"]="mosasauria"
        ann=annotation.loc[annotation.dataset.str.lower().eq(dataset)].set_index("taxon_key")
        table=table.join(ann[["taxon_display","named_limb_reduced","named_mosasauria","lineage"]])
        if table.taxon_display.isna().any():raise ValueError("Missing fixed body-form taxon annotations.")
        table["dataset"]=dataset
        table["seed"]=data.seed
        table["residual_dimension"]=axis+1
        table["orientation"]=orientation
        rng=np.random.default_rng(13)
        for i,group in enumerate(ORDER):
            sub=table.loc[table.group.eq(group)]
            y=len(ORDER)-1-i
            color=PLOT_COLORS[group]
            if sub.empty:continue
            vals=sub.coordinate.to_numpy()
            q025,q25,q75,q975=np.quantile(vals,[.025,.25,.75,.975])
            ax.plot([q025,q975],[y,y],color=color,lw=1.1,alpha=.7)
            ax.plot([q25,q75],[y,y],color=color,lw=5,alpha=.6)
            for status,marker in [("Extant","o"),("Fossil","^")]:
                x=sub.loc[sub.status.eq(status),"coordinate"]
                ax.scatter(x,y+rng.uniform(-.035,.035,len(x)),c=color,s=24,marker=marker,alpha=.5,linewidth=0,zorder=3)
            ax.scatter(vals.mean(),y,c=color,s=48,marker="s",edgecolor="white",linewidth=.5,zorder=4)
            summaries.append({"dataset":dataset,"group":group,"n_taxa":len(vals),"mean":vals.mean(),"q025":q025,"q25":q25,"q75":q75,"q975":q975})
            named=sub.loc[sub.named_limb_reduced.eq(True)]
            if group in {"gekkota","dibamia","lacertoidea"} and not named.empty:
                name={"gekkota":"Pygopodidae","dibamia":"Dibamia","lacertoidea":"Amphisbaenia"}[group]
                ax.annotate(name,(named.coordinate.mean(),y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=7)
                if group=="lacertoidea":
                    width=max(float(named.coordinate.max()-named.coordinate.min())+.15,.2)
                    ax.add_patch(Ellipse((float(named.coordinate.mean()),y),width,.18,fill=False,edgecolor="#333333",lw=.7))
            elif group in {"scincoidea","anguimorpha"}:
                for k,row in enumerate(named.sort_values("coordinate").itertuples()):
                    ax.annotate(row.taxon_display,(row.coordinate,y),xytext=(0,8+8*(k%2)),textcoords="offset points",ha="center",fontsize=6.5,fontstyle="italic",arrowprops={"arrowstyle":"-","lw":.35})
            elif group=="mosasauria":
                focus=["adriosaurus_suessi","aigialosaurus_dalmaticus","clidastes"] if dataset=="rea" else ["pontosaurus","adriosaurus_suessi","dolichosaurus_longicollis","tetrapodophis_amplectus"]
                labels = sub.loc[[key for key in focus if key in sub.index]].sort_values("coordinate")
                anchors = labels.coordinate.to_numpy()
                positions = anchors.copy()
                span = float(table.coordinate.max() - table.coordinate.min())
                for k in range(1,len(positions)):
                    positions[k] = max(positions[k], positions[k-1]+.11*span)
                if len(positions):
                    positions -= max(0., positions[-1]-float(table.coordinate.max()))
                for (_,row), x in zip(labels.iterrows(),positions):
                    ax.annotate(row.taxon_display,(row.coordinate,y),xytext=(x,y+.22),ha="center",va="bottom",fontsize=6.5,fontstyle="italic",arrowprops={"arrowstyle":"-","lw":.35})
        ax.set(yticks=[],ylim=(-.55,len(ORDER)-.3),xlabel="Coordinate (extant mean = 0; SD = 1)")
        ax.axvline(0,color=".8",lw=.7)
        ax.grid(axis="x",alpha=.2)
        ax.set_title(("a  Reeder et al. (2015)" if dataset=="rea" else "b  Simões et al. (2026)"),loc="left")
        tables.append(table.reset_index())
    handles=[Line2D([],[],marker="s",color=PLOT_COLORS[group],linestyle="none",label=group.replace('_',' ').capitalize()) for group in ORDER]
    handles += [Line2D([],[],marker=marker,color="black",linestyle="none",label=status) for status,marker in [("Extant","o"),("Fossil","^")]]
    fig.legend(handles=handles,loc="outside right center",frameon=False,fontsize=8)
    for ext in ("svg","pdf","png"):fig.savefig(output/f"figure_5.{ext}",dpi=400)
    plt.close(fig)
    pd.concat(tables,ignore_index=True).to_csv(output/"figure_5_taxon_coordinates.csv",index=False)
    pd.DataFrame(summaries).to_csv(output/"figure_5_group_summary.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/main"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    render(args.config,args.output_dir)


if __name__=="__main__":main()
