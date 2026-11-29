"""Task 2C packed-cache encode/decode and SDPA decode-step GPU benchmark.

Benchmarks *actual byte-packed* caches, not nominal bit counts. No pretrained
model is loaded: shape matches Qwen2.5-1.5B-Instruct KV geometry.
"""
from __future__ import annotations
import argparse,json,pathlib,statistics,time
import torch
import torch.nn.functional as F
from task2.kv_codec import (encode_layers,decode_layers,theoretical_reference_bytes,
                            full_bytes,packed_bytes)

def now():torch.cuda.synchronize();return time.perf_counter()

def measure(fn,reps=10,warmups=3):
    for _ in range(warmups):obj=fn();del obj
    times=[];alloc=[]
    for i in range(reps):
        torch.cuda.reset_peak_memory_stats()
        start=now()
        obj=fn()
        times.append((now()-start)*1e3)
        alloc.append(torch.cuda.max_memory_allocated())
        del obj
    return {'samples_ms':times,'median_ms':statistics.median(times),
       'peak_allocated_bytes':max(alloc),'repetitions':reps,'warmups':warmups}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    torch.manual_seed(6304)
    # Fixed actual Qwen2.5-1.5B-Instruct KV shape: 28 layers, 2 KV heads, 128 d.
    layers=28;heads=2;d=128
    results=[]
    for batch in (1,8):
        for length in (2048,4096):
            if a.smoke and (batch,length)!=(1,2048):continue
            torch.cuda.empty_cache()
            frozen=[(torch.randn(batch,heads,length,d,device='cuda',dtype=torch.float16),
                     torch.randn(batch,heads,length,d,device='cuda',dtype=torch.float16))
                    for _ in range(layers)]
            q=torch.randn(batch,heads,1,d,device='cuda',dtype=torch.float16)
            for layout,bits in [('tokenwise',4),('channel_key',4),('channel_key',2)]:
                pack=lambda:encode_layers(frozen,layout,bits,measure_errors=False)
                result={'batch':batch,'context_tokens':length,'layout':layout,
                   'bits':bits,'theoretical_full_fp16_bytes':full_bytes(length,layers,heads,d)*batch}
                result['encode']=measure(pack,2 if a.smoke else 10,1 if a.smoke else 3)
                packed=pack()
                result['actual_serialized_bytes']=packed['actual_bytes']
                result['realized_fraction_fp16_bytes']=(packed['actual_bytes']/
                                               result['theoretical_full_fp16_bytes'])
                if bits==4 and layout=='channel_key':
                    expect=theoretical_reference_bytes(length,layers,heads,d)*batch
                    assert expect==packed['actual_bytes'],(expect,packed['actual_bytes'])
                result['decode']=measure(lambda:decode_layers(packed),
                                      2 if a.smoke else 10,1 if a.smoke else 3)
                def packed_decode_step():
                    restored=decode_layers(packed)
                    values=restored.layers[0].values
                    keys=restored.layers[0].keys
                    out=F.scaled_dot_product_attention(q,keys,values,is_causal=False)
                    return out
                result['decode_step_including_unpack']=measure(packed_decode_step,
                                   2 if a.smoke else 10,1 if a.smoke else 3)
                def fp16_step():
                    return F.scaled_dot_product_attention(
                        q,frozen[0][0],frozen[0][1],is_causal=False)
                result['fp16_matched_shape_decode_step']=measure(fp16_step,
                                  2 if a.smoke else 10,1 if a.smoke else 3)
                result['overhead_including_unpack_ms']=(
                    result['decode_step_including_unpack']['median_ms']-
                    result['fp16_matched_shape_decode_step']['median_ms'])
                results.append(result)
                with (a.out/'cache_systems.jsonl').open('a') as f:
                    f.write(json.dumps(result)+'\n')
                print('CACHE SYSTEMS',batch,length,layout,bits,
                   'pack',result['actual_serialized_bytes'],flush=True)
                del packed
            del frozen,q
            torch.cuda.empty_cache()
    (a.out/'completed.json').write_text(json.dumps({
         'finished':True,'smoke':a.smoke,'conditions':len(results),
         'expected_conditions':1*3 if a.smoke else 2*2*3,
         'ten_repetition_protocol':not a.smoke,
         'device':torch.cuda.get_device_name(0),
         'note':'Decode-step kernel isolated to one attention layer; unpack includes all cache layers; not whole-model latency.'},indent=2)+'\n')
    assert len(results)==(3 if a.smoke else 12)
    print('Task 2C systems cost complete',len(results),flush=True)
if __name__=='__main__':main()
