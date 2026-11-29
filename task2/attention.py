"""Task 2A exact dense, online-softmax tiled, and SDPA causal attention."""
from __future__ import annotations
import math,torch
import torch.nn.functional as F

def dense(q,k,v,causal=True):
    scores=(q@k.transpose(-1,-2))*(q.shape[-1]**-.5)
    if causal:
        i=torch.arange(q.shape[-2],device=q.device)[:,None]
        j=torch.arange(k.shape[-2],device=q.device)[None,:]
        scores=scores.masked_fill(j>i,torch.finfo(scores.dtype).min)
    return torch.softmax(scores.float(),dim=-1).to(v.dtype)@v

def online(q,k,v,block=128):
    """Differentiable, unfused Python tiled implementation; tracks tile intermediates."""
    if q.shape[-2]!=k.shape[-2] or k.shape[-2]!=v.shape[-2]:
        raise ValueError('self attention of equal length only')
    n=q.shape[-2];scale=q.shape[-1]**-.5
    outputs=[]
    for i in range(0,n,block):
        query=q[...,i:i+block,:].float()
        qi=torch.arange(i,min(i+block,n),device=q.device)
        m=torch.full(query.shape[:-1],-float('inf'),device=q.device)
        z=torch.zeros_like(m)
        numerator=torch.zeros((*query.shape[:-1],v.shape[-1]),device=q.device)
        for j in range(0,min(i+block,n),block):
            key=k[...,j:j+block,:].float()
            value=v[...,j:j+block,:].float()
            kj=torch.arange(j,min(j+block,n),device=q.device)
            score=(query@key.transpose(-1,-2))*scale
            score=score.masked_fill(kj[None,:]>qi[:,None],-float('inf'))
            tile_max=score.amax(dim=-1)
            mnew=torch.maximum(m,tile_max)
            old=torch.exp(m-mnew)
            weights=torch.exp(score-mnew.unsqueeze(-1))
            z=old*z+weights.sum(dim=-1)
            numerator=old.unsqueeze(-1)*numerator+weights@value
            m=mnew
        outputs.append((numerator/z.clamp_min(1e-30).unsqueeze(-1)).to(v.dtype))
    return torch.cat(outputs,dim=-2)

def sdpa(q,k,v):
    return F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)

def causal_mask(length,kind='dense',window=64,device='cpu'):
    i=torch.arange(length,device=device)[:,None]
    j=torch.arange(length,device=device)[None,:]
    distance=i-j
    causal=(distance>=0)
    if kind=='dense':return causal
    if kind=='local':return causal&(distance<window)
    if kind=='dilated':return causal&((distance<256)&((distance%4)==0))
    raise ValueError(kind)

def linear_elu(q,k,v):
    """Causal ELU+1 linear attention. Explicit prefix states are stored by autograd."""
    q=F.elu(q.float())+1
    k=F.elu(k.float())+1
    v=v.float()
    skv=(k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(dim=-3)
    zk=k.cumsum(dim=-2)
    numerator=torch.einsum('...td,...tdv->...tv',q,skv)
    denominator=(q*zk).sum(dim=-1,keepdim=True).clamp_min(1e-6)
    return (numerator/denominator).to(v.dtype)

def selective_linear_elu(q,k,v,write_gate):
    """Assignment B3: input-dependent selective writes to the SAME ELU recurrent state.

    write_gate: (B,H,T,1) learned sigmoid; both KV numerator and normalizer
    receive identical update gate. During inference only S_KV and Z persist:
    unchanged dimensions/precision relative to linear_elu.
    Training uses explicit differentiable prefix states (like linear_elu).
    """
    q=F.elu(q.float())+1
    k=F.elu(k.float())+1
    v=v.float()
    gate=write_gate.float()
    if gate.shape!=(*q.shape[:-1],1):
        raise ValueError("Expected a scalar per head/token write gate")
    gated_k=k*gate
    skv=(gated_k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(dim=-3)
    zk=gated_k.cumsum(dim=-2)
    numerator=torch.einsum('...td,...tdv->...tv',q,skv)
    denominator=(q*zk).sum(dim=-1,keepdim=True).clamp_min(1e-6)
    return (numerator/denominator).to(v.dtype)
