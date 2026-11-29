"""Published blockwise P3 allocation baselines: OWL (ICML 2024) and AlphaPruning (NeurIPS 2024).

Keep Wanda's within-projection ranking unchanged. Both methods assign one sparsity
to a whole transformer block and enforce assignment-required [0.10, 0.85] bounds.
Published metrics/mappings are cited below; exact integer matching and clipping
are explicit assignment adaptations, not claims of bitwise reproduction.

OWL: Yin et al., https://proceedings.mlr.press/v235/yin24e.html
AlphaPruning: Lu et al., https://proceedings.neurips.cc/paper_files/paper/2024/hash/10fc83943b4540a9524af6fc67a23fef-Abstract-Conference.html
"""
import math
import re
import torch

def block_of(name):
    hit=re.search(r"(?:^|\.)layers\.(\d+)\.",name)
    if hit is None: raise ValueError("Cannot infer transformer block from "+name)
    return int(hit.group(1))

def grouped(mods):
    groups={}
    for name,layer in mods.items():
        groups.setdefault(block_of(name),[]).append((name,layer))
    return dict(sorted(groups.items()))

@torch.no_grad()
def owl_scores(mods,norms,multiplier=5.0):
    """Layerwise Outlier Distribution using activation-weighted Wanda scores."""
    result={}
    diagnostics={}
    for idx,items in grouped(mods).items():
        count=0;outliers=0
        for name,layer in items:
            w=layer.weight.detach().float()
            scores=w.abs()*norms[name].to(w.device).float()[None,:]
            threshold=scores.mean()*multiplier
            outliers+=int((scores>threshold).sum().item())
            count+=scores.numel()
        result[idx]=outliers/max(count,1)
        diagnostics[str(idx)]={"outliers":outliers,"weights":count,
                               "outlier_ratio":result[idx]}
    return result,diagnostics

@torch.no_grad()
def hill_alpha(w,xmin_pos=2.0):
    """PL_Alpha_Hill (Eq. 3, Lu et al.); fixed-finger xmin_mid.

    Spectra are complete FP32 singular-value spectra, not random projections.
    The authors' implementation defines xmin_mid index as int(N/xmin_pos).
    """
    weight=w.detach().float()
    vals=torch.linalg.svdvals(weight).square()
    vals=vals[vals>1e-12]
    vals,_=torch.sort(vals)
    n=vals.numel()
    if n<8: raise RuntimeError("Insufficient positive eigenvalues")
    idx=max(1,min(n-2,int(n/xmin_pos)))
    tail=vals[idx:]
    denom=(tail.log()-vals[idx].log()).sum().item()
    if not math.isfinite(denom) or denom<=0:
        raise RuntimeError("Invalid Hill exponent estimate")
    return 1.0+tail.numel()/denom

@torch.no_grad()
def alpha_scores(mods):
    """AlphaPruning: average PL_Alpha_Hill over eligible matrices in each block."""
    result={};diagnostics={}
    for idx,items in grouped(mods).items():
        measured={}
        for name,layer in items:
            measured[name]=hill_alpha(layer.weight,xmin_pos=2.0)
        result[idx]=sum(measured.values())/len(measured)
        diagnostics[str(idx)]={"pl_alpha_hill":result[idx],
                               "matrices":measured,
                               "xmin_method":"xmin_mid, index=int(N/2)",
                               "spectrum":"complete FP32 singular values"}
    return result,diagnostics

def block_counts(mods):
    return {idx:sum(layer.weight.numel() for _,layer in items)
            for idx,items in grouped(mods).items()}

def _bounded_exact_counts(scores,sizes,target,global_sparsity,lower=.10,upper=.85,minimum_counts=None,maximum_counts=None):
    """Published monotone mappings plus bounded exact global integer matching.

    All block sizes and targets are integers. Fractional sparsities use a single
    additive shift chosen by weighted bisection, then largest fractional remainders.
    """
    keys=sorted(scores)
    vals=[float(scores[k]) for k in keys]
    if any(not math.isfinite(x) for x in vals):raise ValueError("Nonfinite metric")
    lo=min(vals);hi=max(vals)
    if hi-lo<=1e-14:
        norm={k:.5 for k in keys}
    else:
        norm={k:(scores[k]-lo)/(hi-lo) for k in keys}
    # OWL high-outlier -> less sparsity; alpha high-exponent -> more sparsity.
    width=.10
    base={k:global_sparsity+width*(2*norm[k]-1) for k in keys}
    capacity={k:int(sizes[k]) for k in keys}
    minima={k:(int(minimum_counts[k]) if minimum_counts is not None
               else math.ceil(lower*capacity[k])) for k in keys}
    maxima={k:(int(maximum_counts[k]) if maximum_counts is not None
               else math.floor(upper*capacity[k])) for k in keys}
    if any(not 0<=minima[k]<=maxima[k]<=capacity[k] for k in keys):
        raise ValueError('Invalid integer bounds')
    if not sum(minima.values())<=target<=sum(maxima.values()):
        raise ValueError("Infeasible bounded target")
    def real_counts(shift):
        return {k:min(float(maxima[k]),max(float(minima[k]),(base[k]+shift)*capacity[k]))
                for k in keys}
    l=-2.;r=2.
    for _ in range(100):
        mid=(l+r)/2
        if sum(real_counts(mid).values())<target:l=mid
        else:r=mid
    ideal=real_counts((l+r)/2)
    alloc={k:int(math.floor(ideal[k])) for k in keys}
    remaining=target-sum(alloc.values())
    if remaining<0:raise AssertionError("Bisection below target violated")
    ranked=sorted(keys,key=lambda k:(-(ideal[k]-alloc[k]),k))
    for k in ranked:
        if not remaining:break
        if alloc[k]<maxima[k]:
            alloc[k]+=1;remaining-=1
    if remaining:
        for k in keys:
            step=min(remaining,maxima[k]-alloc[k])
            alloc[k]+=step;remaining-=step
            if not remaining:break
    if remaining or sum(alloc.values())!=target:raise AssertionError("Block zero budget")
    return alloc,{"normalized":{str(k):norm[k] for k in keys},
                  "base_sparsity":{str(k):base[k] for k in keys},
                  "exact_block_zeros":{str(k):alloc[k] for k in keys},
                  "bounds":[lower,upper],"mapping_half_width":width}

def block_allocation(mods,metric,method,sparsity):
    sizes=block_counts(mods)
    target=round(sum(sizes.values())*sparsity)
    if method=="owl":
        # Published OWL direction is inverse to LOD: larger outlier ratio => protect.
        scores={k:-float(metric[k]) for k in sizes}
    elif method=="alpha":
        # Higher exponent => less heavy-tailed => higher sparsity.
        scores={k:float(metric[k]) for k in sizes}
    else:raise ValueError(method)
    groups=grouped(mods)
    block_min={idx:sum(math.ceil(.10*layer.weight.numel()) for _,layer in items)
               for idx,items in groups.items()}
    block_max={idx:sum(math.floor(.85*layer.weight.numel()) for _,layer in items)
               for idx,items in groups.items()}
    block_zeros,detail=_bounded_exact_counts(scores,sizes,target,sparsity,
                          minimum_counts=block_min,maximum_counts=block_max)
    result={}
    for idx,items in groups.items():
        block_budget=block_zeros[idx]
        quotas={name:layer.weight.numel()*block_budget/sizes[idx]
                for name,layer in items}
        lower={name:math.ceil(.10*layer.weight.numel()) for name,layer in items}
        upper={name:math.floor(.85*layer.weight.numel()) for name,layer in items}
        local={name:min(upper[name],max(lower[name],math.floor(quotas[name])))
               for name,_ in items}
        delta=block_budget-sum(local.values())
        if delta>0:
            for name,_ in sorted(items,key=lambda kv:(-(quotas[kv[0]]-local[kv[0]]),kv[0])):
                step=min(delta,upper[name]-local[name])
                local[name]+=step
                delta-=step
                if not delta:break
        elif delta<0:
            for name,_ in sorted(items,key=lambda kv:(quotas[kv[0]]-local[kv[0]],kv[0])):
                step=min(-delta,local[name]-lower[name])
                local[name]-=step
                delta+=step
                if not delta:break
        if delta or sum(local.values())!=block_budget:
            raise AssertionError(f'Bounded projection apportionment failed for block {idx}: {delta}')
        result.update(local)
    if sum(result.values())!=target:raise AssertionError("Global exact zeros")
    for name,layer in mods.items():
        n=layer.weight.numel()
        if not math.ceil(.1*n)<=result[name]<=math.floor(.85*n):
            raise AssertionError("Per-projection bound violation: "+name)
    detail["allocation_unit"]="transformer_block"
    detail["target_zeros"]=target
    detail["projection_zeros"]=result
    return result,detail
