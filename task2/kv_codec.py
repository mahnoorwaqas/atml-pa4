"""Task 2C physical 2-/4-bit KV packing and exact serialized-byte accounting.

Group size fixed at 64, FP16 min/offset and scale, round-to-nearest-even,
little-nibble/little-two-bit within packed bytes. Group residuals are FP16.
"""
from __future__ import annotations
import math,torch

GROUP=64
def bytes_of(t):
    return t.numel()*t.element_size()

def group_pack(blocks,bits):
    if bits not in (2,4):raise ValueError('precision')
    if blocks.shape[-1]!=64:raise ValueError('group size')
    shape=blocks.shape[:-1]
    x=blocks.reshape(-1,64).float()
    offset=x.amin(dim=1,keepdim=True)
    scale=((x.amax(dim=1,keepdim=True)-offset)/((1<<bits)-1)).clamp_min(1e-6)
    offset=offset.half()
    scale=scale.half()
    q=torch.round((x-offset.float())/scale.float()).clamp(0,(1<<bits)-1).to(torch.int16)
    pp=8//bits
    q=q.reshape(-1,64//pp,pp)
    packed=torch.zeros((q.shape[0],64//pp),dtype=torch.uint8,device=q.device)
    for i in range(pp):
        packed|=(q[:,:,i]<<(i*bits)).to(torch.uint8)
    return {'packed':packed.reshape(*shape,64//pp),
            'scale':scale.reshape(*shape).contiguous(),
            'offset':offset.reshape(*shape).contiguous(),
            'bits':bits}

def group_unpack(record):
    bits=record['bits'];pp=8//bits
    packed=record['packed'].reshape(-1,64//pp)
    pieces=[(packed.to(torch.int16)>>(i*bits))&((1<<bits)-1) for i in range(pp)]
    values=torch.stack(pieces,dim=-1).reshape(-1,64)
    x=values.float()*record['scale'].float().reshape(-1,1)+record['offset'].float().reshape(-1,1)
    return x.reshape(*record['scale'].shape,64).half()

def packed_bytes(record):
    return sum(bytes_of(record[k]) for k in ('packed','scale','offset'))

def theoretical_reference_bytes(L,nlayers,nkv,head_dim):
    q,r=divmod(L,64)
    return 2*nlayers*nkv*head_dim*(q*(32+4)+2*r)

def full_bytes(L,nlayers,nkv,head_dim):
    return 4*nlayers*nkv*head_dim*L

def _indices(length,fp_selected,device):
    selected=sorted(set(int(i) for i in fp_selected))
    if any(i<0 or i>=length for i in selected):raise ValueError('FP16 index outside context')
    mask=torch.ones(length,dtype=torch.bool,device=device)
    if selected:mask[torch.tensor(selected,device=device)]=False
    quant=torch.where(mask)[0].long()
    n=(quant.numel()//64)*64
    residual=quant[n:]
    fp=torch.sort(torch.cat((torch.tensor(selected,dtype=torch.long,device=device),residual))).values
    return quant[:n],fp

def _pack_tensor(x,n,bits,axis):
    # x: [1,H,n,D], where n is a multiple of 64
    b,h,_,d=x.shape
    if n==0:return None
    if axis=='time':
        blocks=x.permute(0,1,3,2).contiguous().reshape(b,h,d,n//64,64)
    elif axis=='channel':
        if d%64:raise ValueError('head dim must be divisible by 64')
        blocks=x.contiguous().reshape(b,h,n,d//64,64)
    else:raise ValueError(axis)
    return group_pack(blocks,bits)

def _unpack_tensor(item,n,d,axis):
    if item is None:raise ValueError('no packed data')
    x=group_unpack(item)
    b,h=x.shape[:2]
    if axis=='time':
        return x.reshape(b,h,d,n).permute(0,1,3,2).contiguous()
    return x.reshape(b,h,n,d)

def encode_layers(frozen,layout='channel_key',bits=4,fp_selected=(),measure_errors=True):
    """Return an actually packed, self-contained GPU cache representation.

    Cache input: list of (rotary-encoded keys,values) shaped [1,H,L,D].
    A single shared index vector is stored once for all layers.
    """
    if layout not in ('channel_key','tokenwise'):raise ValueError(layout)
    if bits not in (2,4):raise ValueError(bits)
    if not frozen:raise ValueError('no layers')
    length=frozen[0][0].shape[-2];device=frozen[0][0].device
    qidx,fidx=_indices(length,fp_selected,device)
    qn=qidx.numel();d=frozen[0][0].shape[-1]
    layers=[];count=0;errors={'K_l2':0.,'V_l2':0.,'K_abs_max':0.,'V_abs_max':0.}
    for k,v in frozen:
        if k.shape!=v.shape or k.shape[-2]!=length:raise ValueError('KV mismatch')
        qk=k.index_select(2,qidx);qv=v.index_select(2,qidx)
        fk=k.index_select(2,fidx).contiguous()
        fv=v.index_select(2,fidx).contiguous()
        kp=_pack_tensor(qk,qn,bits,'time' if layout=='channel_key' else 'channel') if qn else None
        vp=_pack_tensor(qv,qn,bits,'channel') if qn else None
        record={'kp':kp,'vp':vp,'fp_k':fk,'fp_v':fv}
        layers.append(record)
        count+=bytes_of(fk)+bytes_of(fv)
        if qn:
            count+=packed_bytes(kp)+packed_bytes(vp)
            if measure_errors:
                krec=_unpack_tensor(kp,qn,d,'time' if layout=='channel_key' else 'channel')
                vrec=_unpack_tensor(vp,qn,d,'channel')
                errors['K_l2']+=float((qk.float()-krec.float()).square().sum())
                errors['V_l2']+=float((qv.float()-vrec.float()).square().sum())
                errors['K_abs_max']=max(errors['K_abs_max'],float((qk.float()-krec.float()).abs().max()))
                errors['V_abs_max']=max(errors['V_abs_max'],float((qv.float()-vrec.float()).abs().max()))
    # Sparse/hybrid index metadata stored once across all heads/layers.
    # Uniform layouts infer the residual indices from the original length.
    if fp_selected:
        ids=fidx.to(torch.int32).contiguous()
        count+=bytes_of(ids)
    else:ids=None
    count+=0  # shape/length included in protocol metadata, not GPU payload
    total_values=sum(k.numel()+v.numel() for k,v in frozen)
    errors['K_rmse']=math.sqrt(errors['K_l2']/max(total_values//2,1))
    errors['V_rmse']=math.sqrt(errors['V_l2']/max(total_values//2,1))
    return {'kind':'quant','bits':bits,'layout':layout,'layers':layers,
            'qidx':qidx,'fidx':fidx,'index_payload':ids,'length':length,
            'actual_bytes':count,'errors':errors}

def decode_layers(package):
    from transformers.cache_utils import DynamicCache
    assert package['kind']=='quant'
    qidx=package['qidx'];fidx=package['fidx']
    n=package['length'];qn=qidx.numel()
    cache=DynamicCache()
    for i,rec in enumerate(package['layers']):
        fpk,fpv=rec['fp_k'],rec['fp_v']
        b,h,_,d=fpk.shape
        k=torch.empty((b,h,n,d),dtype=fpk.dtype,device=fpk.device)
        v=torch.empty_like(k)
        if qn:
            k.index_copy_(2,qidx,_unpack_tensor(rec['kp'],qn,d,
                 'time' if package['layout']=='channel_key' else 'channel'))
            v.index_copy_(2,qidx,_unpack_tensor(rec['vp'],qn,d,'channel'))
        if fidx.numel():
            k.index_copy_(2,fidx,fpk);v.index_copy_(2,fidx,fpv)
        cache.update(k,v,i)
    return cache

def encode_eviction(frozen,indices):
    from transformers.cache_utils import DynamicCache
    length=frozen[0][0].shape[-2]
    idx=torch.tensor(sorted(set(indices)),device=frozen[0][0].device,dtype=torch.long)
    if idx.numel()==0 or idx[0]<0 or idx[-1]>=length:raise ValueError('eviction indices')
    cache=DynamicCache()
    for layer,(k,v) in enumerate(frozen):
        cache.update(k.index_select(2,idx),v.index_select(2,idx),layer)
    return {'kind':'eviction','cache':cache,'retained':idx,
       'actual_bytes':sum(bytes_of(k.index_select(2,idx))+bytes_of(v.index_select(2,idx))
            for k,v in frozen)+4*idx.numel(),'length':length}

def fp_budget_count(L,reference,nlayers,nkv,d):
    per=4*nlayers*nkv*d+4
    return min(L,reference//per)

def uniform_pack_test():
    for precision in (2,4):
        x=torch.randn(11,64)
        p=group_pack(x,precision)
        y=group_unpack(p)
        assert y.shape==x.shape
        assert packed_bytes(p)==11*(64*precision//8+4)
        assert (x-y).abs().max()<3.,(x-y).abs().max()
    print('Packing 2/4 bits: 64-element group byte accounting PASS')
if __name__=='__main__':uniform_pack_test()
