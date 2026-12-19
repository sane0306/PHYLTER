#!/usr/bin/env python3
"""Extended Data Fig. 2a: the 20 illustrated REA taxa, observed and reconstructed."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.character_analysis import load_character_model, taxon_indices
from src.config import project_path
from src.decoder_traversal import decoder_probabilities
from src.latent_figures import load_figures_data
from src.pseudo_fossil import pruned_tree
from src.utils import norm_name

TAXA = ["Sphenodon_punctatus", "Dibamus_novaeguineae", "Strophurus_ciliaris", "Eublepharis_macularius",
        "Gonatodes_albogularis", "Plestiodon_fasciatus", "Cricosaura_typica", "Cordylosaurus_subtessellatus",
        "Callopistes_maculatus", "Takydromus_sexlineatus", "Rhineura_floridana", "Amphisbaena_fuliginosa",
        "Elgaria_multicarinata", "Typhlophis_squamosus", "Loxocemus_bicolor", "Petrosaurus_mearnsi",
        "Brookesia_brygooi", "Uromastyx_aegyptia", "Agama_agama", "Calotes_emma"]
STATE_COLORS = {0:"#5799BF", 1:"#E9B451", 2:"#D69ABD", 3:"#50B49A", 4:"#E8D86B"}


def render(data, output):
    model, bundle, mu = load_character_model(data)
    selected = {norm_name(name) for name in TAXA}
    tree = pruned_tree(data.tree, [tip.name for tip in data.tree.get_terminals() if norm_name(tip.name) not in selected])
    # Preserve the corrected topology while retaining the illustrated order where possible.
    rank = {norm_name(name): i for i, name in enumerate(TAXA)}
    for node in tree.find_clades(order="postorder"):
        node.clades.sort(key=lambda child: min(rank[norm_name(t.name)] for t in child.get_terminals()))
    tips = tree.get_terminals()
    order = [norm_name(t.name) for t in tips]
    if set(order) != selected:
        raise ValueError("Some illustrated taxa are missing from the corrected tree.")
    ids = taxon_indices(bundle, order)
    with torch.inference_mode():
        probs = decoder_probabilities(model, mu[ids])
    traits = bundle["trait_names"]
    observed = np.full((len(ids), len(traits)), 5, dtype=int)
    reconstructed = observed.copy()
    observed_codes = np.full((len(ids), len(traits)), "?", dtype=object)
    agreement = np.zeros((len(ids), len(traits)), dtype=bool)
    scored = agreement.copy()
    for j, probability in enumerate(probs):
        if probability is None:
            continue
        pred = probability.argmax(1).cpu().tolist()
        observed_states = bundle["Y_soft_list"][j][ids].gt(0).tolist()
        mapping = bundle["rev_maps"][j]
        for i, (state, present) in enumerate(zip(pred, observed_states)):
            states = [k for k, flag in enumerate(present) if flag]
            if not states:
                continue
            obs_code = mapping[states[0]] if len(states) == 1 else 6
            predicted_code = mapping[state]
            if predicted_code not in STATE_COLORS or obs_code not in {*STATE_COLORS, 6}:
                raise ValueError(f"Unexpected state code in {traits[j]}.")
            observed[i,j] = obs_code
            observed_codes[i,j] = "|".join(str(mapping[k]) for k in states)
            reconstructed[i,j] = predicted_code
            if len(states) == 1:
                scored[i,j] = True
                agreement[i,j] = state == states[0]
    rates = agreement.sum(1) / scored.sum(1)
    image = np.full((3*len(ids)-1,len(traits)),7,dtype=int)
    image[0::3] = observed
    image[1::3] = reconstructed
    cmap = ListedColormap([STATE_COLORS[i] for i in range(5)] + ["#DEDEDE", "#555555", "white"])
    norm = BoundaryNorm(np.arange(9)-.5,cmap.N)
    fig,axes=plt.subplots(1,4,figsize=(15,7.2),gridspec_kw={"width_ratios":[1.1,2.7,12.8,1.4]},layout="constrained")
    ax_tree, ax_names, ax, ax_score = axes
    y = {tip:3*i+.5 for i,tip in enumerate(tips)}
    depths=tree.depths()
    def draw(node):
        if node.is_terminal():return y[node]
        child_y=[draw(child) for child in node.clades]
        pos=(min(child_y)+max(child_y))/2
        ax_tree.plot([depths[node]]*2,[min(child_y),max(child_y)],color="black",lw=.75)
        for child,cy in zip(node.clades,child_y):ax_tree.plot([depths[node],depths[child]],[cy,cy],color="black",lw=.75)
        return pos
    draw(tree.root)
    for i,taxon in enumerate(order):
        pos=3*i+.5
        ax_names.text(.98,pos,str(data.metadata.loc[taxon,"taxon"]).replace('_',' '),ha="right",va="center",fontstyle="italic",fontsize=8)
        ax_score.text(.35,pos,f"{100*rates[i]:.1f}",ha="center",va="center",fontsize=8)
    for side in (ax_tree,ax_names,ax_score):
        side.set_ylim(len(image)-.5,-.5)
        side.axis("off")
    ax_score.set_title("Agreement (%)",fontsize=9)
    ax.imshow(image,cmap=cmap,norm=norm,aspect="auto",interpolation="nearest")
    ax.set(yticks=[],xlabel="Characters")
    ticks=[0,*range(49,len(traits),50)]
    ax.set_xticks(ticks,[str(x+1) for x in ticks])
    ax.tick_params(top=True,labeltop=False,labelsize=8)
    fig.text(.015,.97,"a",fontweight="bold",fontsize=11)
    fig.legend(handles=[Patch(facecolor=color,label=f"State {state}") for state,color in STATE_COLORS.items()]+[Patch(facecolor="#555555",label="Polymorphic"),Patch(facecolor="#DEDEDE",label="Missing")],
               title="Each OTU: upper row observed; lower row reconstructed",loc="outside upper right",ncol=4,fontsize=8,frameon=True)
    for ext in ("svg","pdf","png"):fig.savefig(output/f"extended_data_figure_2a.{ext}",dpi=400)
    plt.close(fig)
    pd.DataFrame({"taxon":order,"n_scored":scored.sum(1),"n_correct":agreement.sum(1),"accuracy":rates}).to_csv(output/"extended_data_figure_2a_agreement.csv",index=False)
    pd.DataFrame(observed_codes,index=order,columns=traits).to_csv(output/"extended_data_figure_2a_observed.csv")
    pd.DataFrame(reconstructed,index=order,columns=traits).replace({5:"?",6:"polymorphic"}).to_csv(output/"extended_data_figure_2a_reconstructed.csv")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    render(load_figures_data("rea",args.config),args.output_dir)


if __name__=="__main__":main()
