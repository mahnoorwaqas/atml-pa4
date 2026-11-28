"""Task 2A operator microbenchmarks and numerical checks on an actual CUDA GPU."""
from __future__ import annotations
import argparse,json,math,os,pathlib,time,traceback
import torch
from task2.attention import dense,online,sdpa

def elapsed(fn,rep=10,warmup=3):
    for _ in range(warmup):fn()
    torch.cuda.synchronize()
    times=[];alloc=[];reserve=[]
    for _ in range(rep):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();start=time.perf_counter()
        fn();torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        alloc.append(torch.cuda.max_memory_allocated())
        reserve.append(torch.cuda.max_memory_reserved())
    return {'median_ms':sorted(times)[len(times)//2],'samples_ms':times,
      'peak_allocated_bytes':max(alloc),'peak_reserved_bytes':max(reserve),
      'repetitions':rep}

def backend():
    return {'flash_enabled':torch.backends.cuda.flash_sdp_enabled(),
      'mem_efficient_enabled':torch.backends.cuda.mem_efficient_sdp_enabled(),
      'math_enabled':torch.backends.cuda.math_sdp_enabled(),
      'note':'SDPA backend may be dispatched automatically; backend flags are eligibility, not observed dispatch.'}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('Task 2A requires CUDA')
    torch.manual_seed(6304)
    cfg={'B':2,'H':4,'d':64,'lengths':[256,512,1024,2048,4096,8192],
         'dtypes':['float16','float32'],'reps':10,'warmup':3,
         'pytorch':torch.__version__,'device':torch.cuda.get_device_name(0),
         'backend':backend(),'tiling':'unfused autograd with saved intermediate tiles'}
    (a.out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    rows=[]
    lengths=[256] if a.smoke else cfg['lengths']
    for d in ('float16','float32'):
        dtype=getattr(torch,d)
        for n in lengths:
            methods=['sdpa','tiled']+(['dense'] if n<=2048 else [])
            if n>=4096:methods=['sdpa','tiled']
            if n==8192:methods=['sdpa','tiled'] if dtype==torch.float16 else ['sdpa']
            if a.smoke:methods=['dense','tiled','sdpa']
            q=torch.randn(2,4,n,64,device='cuda',dtype=dtype)/math.sqrt(64)
            k=torch.randn_like(q);v=torch.randn_like(q)
            for name in methods:
                fn={'dense':lambda x,y,z:dense(x,y,z),
                    'tiled':lambda x,y,z:online(x,y,z,128),
                    'sdpa':lambda x,y,z:sdpa(x,y,z)}[name]
                result={'length':n,'dtype':d,'operator':name}
                try:
                    with torch.no_grad():
                        if n<=1024:
                            ref=dense(q.float(),k.float(),v.float())
                            got=fn(q,k,v).float()
                            result['max_output_err_vs_fp32']=float((ref-got).abs().max())
                            del ref,got
                    def forward():return fn(q,k,v)
                    result['forward']=elapsed(forward,10 if not a.smoke else 2,3 if not a.smoke else 1)
                    qg=q.detach().requires_grad_(True)
                    kg=k.detach().requires_grad_(True)
                    vg=v.detach().requires_grad_(True)
                    def both():
                        qg.grad=kg.grad=vg.grad=None
                        y=fn(qg,kg,vg)
                        y.float().square().mean().backward()
                    result['forward_backward']=elapsed(both,10 if not a.smoke else 2,3 if not a.smoke else 1)
                    if n<=512:
                        qf=q.detach().float().requires_grad_(True)
                        kf=k.detach().float().requires_grad_(True)
                        vf=v.detach().float().requires_grad_(True)
                        dense(qf,kf,vf).square().mean().backward()
                        result['gradient_mae_vs_fp32']={
                          label:float((val.grad.float()-orig.grad).abs().mean())
                          for label,val,orig in [('q',qg,qf),('k',kg,kf),('v',vg,vf)]}
                    result['status']='complete'
                except (torch.cuda.OutOfMemoryError,RuntimeError) as e:
                    result['status']='unsupported_or_oom'
                    result['error']=str(e)[-800:]
                    torch.cuda.empty_cache()
                rows.append(result)
                with (a.out/'operators.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
                print('TASK2A',n,d,name,result['status'],flush=True)
    # Explicit future perturbation causality check.
    q=torch.randn(1,1,32,64,device='cuda')
    k=torch.randn_like(q);v=torch.randn_like(q)
    reference=dense(q,k,v)
    k[...,16:,:]+=25;v[...,16:,:]+=25
    error=(reference[...,:16,:]-dense(q,k,v)[...,:16,:]).abs().max()
    assert error<1e-5,error
    (a.out/'completed.json').write_text(json.dumps({
      'finished':True,'smoke':a.smoke,'rows':len(rows),
      'all_rows_resolved':all(x['status'] in ('complete','unsupported_or_oom') for x in rows),
      'causal_future_max_error':float(error)},indent=2))
    print('TASK2A COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
