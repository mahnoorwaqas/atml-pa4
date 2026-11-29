"""Produce Task 1 report figures from archived Task 1 analysis, with no manually entered measurements."""
import argparse,json,pathlib,re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument("--summary",type=pathlib.Path,required=True)
p.add_argument("--out",type=pathlib.Path,required=True)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
root=a.summary
rows={v["condition"]:v for v in json.loads((root/"all_results.json").read_text())}
plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
def save(fig,name):
    fig.savefig(a.out/name,bbox_inches="tight")
    plt.close(fig)
# Matched-sparsity pruning trade-off: logarithmic y-axis avoids hiding high-sparsity failures.
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,metric,title in zip(axes,("wiki_ppl","c4_ppl"),("WikiText-2","C4 validation")):
    for label,keys,marker in [
        ("Magnitude",("mag25","mag50","mag75"),"o"),
        ("Wanda",("wanda25","wanda50","wanda75"),"s"),
        ("OWL",("owl50","owl75"),"D"),
        ("Wanda 2:4",("structured50",),"^")]:
        ax.plot([100*rows[k]["eligible_sparsity"] for k in keys],
                [rows[k][metric] for k in keys],marker=marker,label=label)
    ax.set(xlabel="Eligible-weight sparsity (%)",ylabel="Perplexity (log axis)",title=title)
    ax.set_yscale("log")
    ax.grid(alpha=.25)
axes[0].legend(fontsize=8)
fig.tight_layout()
save(fig,"task1_pruning_quality.pdf")
# Actual packed bytes, not average bit width; compare Q1, Q2, Q3, FP16.
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,metric,title in zip(axes,("wiki_ppl","c4_ppl"),("WikiText-2","C4 validation")):
    for label,keys,marker in [
        ("Uniform PTQ",("int3","int4","int8"),"o"),
        ("AWQ",("awq3","awq4","awq8"),"s"),
        ("Mixed",("mixed3","mixed4"),"D")]:
        ax.plot([rows[k]["total_packed_bytes"]/1e9 for k in keys],
                [rows[k][metric] for k in keys],marker=marker,label=label)
    ax.axhline(rows["baseline"][metric],ls=":",label="FP16 reference")
    ax.set(xlabel="Total estimated packed storage (GB)",ylabel="Perplexity",title=title)
    ax.grid(alpha=.25)
axes[0].legend(fontsize=8)
fig.tight_layout()
save(fig,"task1_quant_quality.pdf")
# Separate OWL sensitivity and resulting actual allocation per block.
fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
for key in ("owl50","owl75"):
    v=json.loads((root/(key+"_sensitivity_allocation.json")).read_text())
    blocks=sorted(map(int,v["literature_sensitivity"]))
    ratio=[v["literature_sensitivity"][str(i)]["outlier_ratio"] for i in blocks]
    sp=[100*v["literature_allocation"]["exact_block_zeros"][str(i)]/
        v["literature_sensitivity"][str(i)]["weights"] for i in blocks]
    axes[0].plot(blocks,ratio,label=key)
    axes[1].plot(blocks,sp,label=key)
axes[0].set_ylabel("Outlier ratio")
axes[1].set_ylabel("Allocated sparsity (%)")
axes[1].set_xlabel("Transformer block")
axes[0].legend(fontsize=8)
for ax in axes:ax.grid(alpha=.25)
fig.tight_layout()
save(fig,"task1_owl_sensitivity_allocation.pdf")
# Per-projection mixed-precision allocation heatmap.
fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
projs=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")
for ax,key in zip(axes,("mixed4","mixed3")):
    bits=json.loads((root/(key+"_sensitivity_allocation.json")).read_text())["bits_by_projection"]
    matrix=np.full((len(projs),28),np.nan)
    for name,b in bits.items():
        i=int(re.search(r"layers\.(\d+)\.",name).group(1))
        matrix[projs.index(name.rsplit(".",1)[-1]),i]=b
    assert np.isfinite(matrix).all()
    im=ax.imshow(matrix,aspect="auto",vmin=2,vmax=8,interpolation="nearest")
    ax.set_yticks(range(7),projs)
    ax.set_title(key)
axes[-1].set_xlabel("Transformer block")
fig.subplots_adjust(right=.85,hspace=.4)
fig.colorbar(im,ax=list(axes),label="Assigned bits",shrink=.65)
save(fig,"task1_mixed_bitmaps.pdf")
# Calibration proxy versus held-out quality; diagnostic, not a tuning criterion.
fig,ax=plt.subplots(figsize=(7,4))
for key in ("wanda50","owl50","wanda75","owl75"):
    proj=json.loads((root/(key+"_projection_map.json")).read_text())
    mse=np.mean([v["calibration_output_mse_proxy"] for v in proj.values()])
    ax.scatter(mse,rows[key]["wiki_ppl"])
    ax.annotate(key,(mse,rows[key]["wiki_ppl"]),xytext=(3,3),textcoords="offset points")
ax.set(xlabel="Mean projection calibration output-error proxy",
       ylabel="WikiText-2 perplexity (log axis)")
ax.set_yscale("log");ax.grid(alpha=.25)
fig.tight_layout()
save(fig,"task1_calibration_vs_quality.pdf")
print("Created five Task 1 figures from archived per-condition results")
