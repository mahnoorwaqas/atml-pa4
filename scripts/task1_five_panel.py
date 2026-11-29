"""Five adjacent Task 1 result panels, rendered from archived measurements."""
import argparse,json,pathlib,re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
p=argparse.ArgumentParser();p.add_argument("--summary",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
root=a.summary
rows={r["condition"]:r for r in json.loads((root/"all_results.json").read_text())}
plt.rcParams.update({"font.size":7.3,"axes.titlesize":8.3,"axes.labelsize":7,"pdf.fonttype":42,"savefig.dpi":220})
colors={"Magnitude":"#999999","Wanda":"#1f77b4","OWL":"#ff7f0e","PTQ":"#2ca02c","AWQ":"#9467bd","Mixed":"#d62728"}
fig,axs=plt.subplots(1,5,figsize=(16,3.55),gridspec_kw={"wspace":.38})
for i,(metric,title) in enumerate((("wiki_ppl","WikiText-2"),("c4_ppl","C4"))):
    ax=axs[i]
    for label,keys,marker in (("Magnitude",("mag25","mag50","mag75"),"o"),("Wanda",("wanda25","wanda50","wanda75"),"s"),("OWL",("owl50","owl75"),"D")):
        ax.plot([100*rows[k]["eligible_sparsity"] for k in keys],[rows[k][metric] for k in keys],color=colors[label],lw=1.35,marker=marker,ms=4)
    ax.set(xlabel="Sparsity (%)",ylabel="Perplexity (log)",title=f"({chr(97+i)}) {title} pruning",xlim=(20,80))
    ax.set_xticks([25,50,75]);ax.set_yscale("log");ax.grid(alpha=.2)
for i,(metric,title) in enumerate((("wiki_ppl","WikiText-2"),("c4_ppl","C4")),2):
    ax=axs[i]
    for label,keys,marker in (("PTQ",("int3","int4","int8"),"o"),("AWQ",("awq3","awq4","awq8"),"s"),("Mixed",("mixed3","mixed4"),"D")):
        ax.plot([rows[k]["total_packed_bytes"]/1e9 for k in keys],[rows[k][metric] for k in keys],color=colors[label],lw=1.35,marker=marker,ms=4)
    ax.axhline(rows["baseline"][metric],ls=":",lw=1,color="#777777")
    ax.set(xlabel="Packed size (GB)",ylabel="Perplexity",title=f"({chr(97+i)}) {title} quant.")
    ax.grid(alpha=.2)
ax=axs[4]
for k,label,color in (("owl50","OWL 50%","#2ca02c"),("owl75","OWL 75%","#ff7f0e")):
    item=json.loads((root/(k+"_sensitivity_allocation.json")).read_text())
    blocks=sorted(map(int,item["literature_sensitivity"]))
    rates=[100*item["literature_allocation"]["exact_block_zeros"][str(b)]/item["literature_sensitivity"][str(b)]["weights"] for b in blocks]
    ax.plot(blocks,rates,color=color,marker=".",lw=1.3,ms=2)
ax.set(xlabel="Transformer block",ylabel="Allocated sparsity (%)",title="(e) OWL allocation",xlim=(0,27))
ax.set_xticks([0,7,14,21,27]);ax.grid(alpha=.2)
legend=[Line2D([0],[0],marker=m,color=colors[n],lw=1.4,ms=4,label=n) for n,m in (("Magnitude","o"),("Wanda","s"),("OWL","D"),("PTQ","o"),("AWQ","s"),("Mixed","D"))]
legend += [Line2D([0],[0],color="#777777",ls=":",label="FP16 ref."),Line2D([0],[0],color="#2ca02c",label="OWL 50%"),Line2D([0],[0],color="#ff7f0e",label="OWL 75%")]
fig.legend(handles=legend,loc="upper center",ncol=9,frameon=False,bbox_to_anchor=(.5,1.015),columnspacing=1.2)
fig.subplots_adjust(top=.73,bottom=.24,left=.045,right=.994)
for ext in ("pdf","png"):fig.savefig(a.out/("task1_five_panel."+ext),bbox_inches="tight")
plt.close(fig)
print("Five-panel Task 1 figure generated")
