"""Small pre-norm decoder for fixed Task 2B MQAR query-position classification."""
from __future__ import annotations
import math,torch
from torch import nn
from torch.nn import functional as F
from task2.attention import linear_elu,selective_linear_elu,causal_mask

class Attention(nn.Module):
    def __init__(self,width=128,heads=4,mode='dense'):
        super().__init__()
        self.width=width;self.heads=heads;self.dim=width//heads
        self.mode=mode;self.qkv=nn.Linear(width,3*width,bias=True)
        self.proj=nn.Linear(width,width,bias=True)
        self.write_gate=(nn.Linear(width,heads,bias=True)
                         if mode=='selective' else None)
    def forward(self,x,override=None):
        b,n,w=x.shape
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        def reshape(y):return y.reshape(b,n,self.heads,self.dim).transpose(1,2)
        q,k,v=map(reshape,(q,k,v))
        mode=override or self.mode
        if mode=='linear':
            y=linear_elu(q,k,v)
        elif mode=='selective':
            if self.write_gate is None:raise ValueError('Missing selective write gate')
            gate=torch.sigmoid(self.write_gate(x)).transpose(1,2).unsqueeze(-1)
            y=selective_linear_elu(q,k,v,gate)
        elif mode=='mixed_dilated':
            # Explicit dense head-specific boolean masks: this is not a sparse kernel.
            local=causal_mask(n,'local',device=x.device)
            dilated=causal_mask(n,'dilated',device=x.device)
            masks=torch.stack([local,local,dilated,dilated])[None,:,:,:]
            logits=(q@k.transpose(-1,-2))*self.dim**-.5
            logits=logits.masked_fill(~masks,torch.finfo(logits.dtype).min)
            y=torch.softmax(logits.float(),dim=-1).to(v.dtype)@v
        else:
            mask=causal_mask(n,'local' if mode=='local' else 'dense',device=x.device)
            logits=(q@k.transpose(-1,-2))*self.dim**-.5
            logits=logits.masked_fill(~mask,torch.finfo(logits.dtype).min)
            y=torch.softmax(logits.float(),dim=-1).to(v.dtype)@v
        return self.proj(y.transpose(1,2).reshape(b,n,w))

class Block(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.n1=nn.LayerNorm(128)
        self.att=Attention(mode=mode)
        self.n2=nn.LayerNorm(128)
        self.ff=nn.Sequential(nn.Linear(128,512),nn.GELU(),
                              nn.Linear(512,128))
    def forward(self,x,override=None):
        x=x+self.att(self.n1(x),override)
        return x+self.ff(self.n2(x))

class MQARModel(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.emb=nn.Embedding(256,128)
        self.blocks=nn.ModuleList([Block(mode),Block(mode)])
        self.norm=nn.LayerNorm(128)
        self.head=nn.Linear(128,64)
        p=torch.arange(256).float()[:,None]
        frequencies=torch.exp(torch.arange(0,128,2).float()*
                              (-math.log(10000.)/128.))
        pe=torch.zeros(256,128)
        pe[:,0::2]=torch.sin(p*frequencies)
        pe[:,1::2]=torch.cos(p*frequencies)
        self.register_buffer('positions',pe,persistent=False)
    def forward(self,tokens,query_positions,override=None):
        x=self.emb(tokens)+self.positions[:tokens.shape[1]]
        for block in self.blocks:x=block(x,override)
        x=self.norm(x)
        ix=query_positions.unsqueeze(-1).expand(-1,-1,128)
        x=x.gather(1,ix)
        return self.head(x)
    def parameters_count(self):
        return sum(p.numel() for p in self.parameters())
