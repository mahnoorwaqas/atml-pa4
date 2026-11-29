"""PA4 Task 2C: FP16 full-cache control and five matched-byte KV policies.

All Qwen inference stays on SDPA. Scoring captures rotated question Q projections
with a forward hook, never the gold evidence span. All keys retain pre-existing
absolute RoPE and all new tokens use their original absolute position_ids.
"""
from __future__ import annotations
import argparse,collections,gc,gzip,json,math,pathlib,re,time
import numpy as np,torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from task2.kv_codec import (encode_layers,decode_layers,encode_eviction,fp_budget_count,
     theoretical_reference_bytes,full_bytes,bytes_of)

MODEL='Qwen/Qwen2.5-1.5B-Instruct'
POLICIES=('fp16_full','fp16_sink_recent','fp16_question',
          'int4_tokenwise','int4_channel_key','hybrid_fp16_int2')
MARKER='QUESTION_BEGIN\n'
def timestamp():torch.cuda.synchronize();return time.perf_counter()
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=str)+'\n')

def records(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]

def template_split(tokenizer,row):
    text=row['user_text'];where=text.rfind(MARKER)
    if where<0:raise RuntimeError('Missing staff QUESTION_BEGIN marker '+row['id'])
    rendered=tokenizer.apply_chat_template(
        [{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
    source_start=rendered.find(text)
    if source_start<0:raise RuntimeError('Rendered chat template lost original user text')
    question_start=source_start+where
    offsets=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
    ids=offsets['input_ids'];ranges=offsets['offset_mapping']
    official=tokenizer.apply_chat_template(
        [{'role':'user','content':text}],tokenize=True,add_generation_prompt=True)
    if official!=ids:raise RuntimeError('Chat template tokenization/offset mismatch')
    # Preserve only tokens whose original character interval ends before question.
    # A tokenizer boundary-crossing token is placed in the suffix, never split.
    # Find the first token crossing/starting the question boundary; special
    # chat tokens can have (0,0) offsets even AFTER the question.
    context_len=next((i for i,(start,end) in enumerate(ranges)
                      if end>question_start),None)
    if context_len is None:raise RuntimeError('Question marker has no encoded tokens')
    if context_len<512 or len(ids)-context_len>128:
        raise RuntimeError('Unexpected question boundary/token count '+row['id']+
             f' context={context_len},suffix={len(ids)-context_len}')
    e0=source_start+row['evidence_char_start']
    e1=source_start+row['evidence_char_end']
    evidence=[i for i,(start,end) in enumerate(ranges[:context_len])
              if max(start,e0)<min(end,e1)]
    if not evidence:raise RuntimeError('Evidence vanished during tokenization '+row['id'])
    return (torch.tensor([ids],device='cuda'),context_len,
            evidence,{'actual_tokens':len(ids),
             'context_tokens':context_len,'question_suffix_tokens':len(ids)-context_len,
             'evidence_token_count':len(evidence),'question_char_offset':where,
             'source_start_char':source_start})

def frozen_from_cache(cache):
    return [(layer.keys.detach(),layer.values.detach()) for layer in cache.layers]

def fresh_cache(frozen):
    cache=DynamicCache()
    for i,(k,v) in enumerate(frozen):cache.update(k,v,i)
    return cache

def absolute_forward(model,input_ids,cache,absolute_start):
    n=input_ids.shape[1];physical=cache.get_seq_length()
    # cache_position is the physical slot; position_ids preserve original RoPE.
    return model(input_ids=input_ids,past_key_values=cache,use_cache=True,
       cache_position=torch.arange(physical,physical+n,device=input_ids.device),
       position_ids=torch.arange(absolute_start,absolute_start+n,
                                 device=input_ids.device)[None,:])

def q_importance(model,suffix,original_start,frozen):
    """Qwen rotated question projections scored against saved rotary K in FP32.

    All layers are included, Qwen GQA Q heads are grouped to native KV heads,
    and each question token attends to all older context positions.
    """
    captures={}
    hooks=[]
    for i,layer in enumerate(model.model.layers):
        def hook(_module,_args,output,index=i):
            captures[index]=output.detach()
        hooks.append(layer.self_attn.q_proj.register_forward_hook(hook))
    try:
        full_cache=fresh_cache(frozen)
        with torch.inference_mode():
            output=absolute_forward(model,suffix,full_cache,original_start)
        suffix_logits=output.logits[0,-1].float().detach()
    finally:
        for h in hooks:h.remove()
    if len(captures)!=len(frozen):
        raise RuntimeError('Missing Q projection hooks')
    n=suffix.shape[1]
    head_dim=frozen[0][0].shape[-1]
    Hkv=frozen[0][0].shape[1]
    Hq=model.config.num_attention_heads
    if Hq%Hkv:raise RuntimeError('GQA grouping noninteger')
    pid=torch.arange(original_start,original_start+n,device='cuda')[None,:]
    dummy=torch.empty((1,n,model.config.hidden_size),dtype=torch.float16,device='cuda')
    cos,sin=model.model.rotary_emb(dummy,pid)
    L=frozen[0][0].shape[-2]
    aggregate=torch.zeros(L,device='cuda',dtype=torch.float32)
    for i,(key,_) in enumerate(frozen):
        q=captures[i].reshape(1,n,Hq,head_dim).transpose(1,2)
        # Q projections are unrotated; KV keys in cache are already RoPE rotated.
        rotated=apply_rotary_pos_emb(q,q,cos,sin)[0][0]
        rotated=rotated.reshape(Hkv,Hq//Hkv,n,head_dim).float().mean(dim=1)
        weights=torch.einsum('hsd,hld->hsl',rotated,key[0].float())/math.sqrt(head_dim)
        probs=torch.softmax(weights,dim=-1)
        aggregate+=probs.mean(dim=(0,1))
    del captures
    return (aggregate/len(frozen)),suffix_logits

def choose_eviction(length,keep,importance,aware):
    required=set(range(min(8,length)))|set(range(max(0,length-64),length))
    if keep<len(required):raise RuntimeError('Matched INT4 budget cannot hold 72 safeguards')
    candidates=[i for i in range(length) if i not in required]
    if aware:
        # Sort deterministically by descending attention relevance, then position.
        candidates.sort(key=lambda i:(-float(importance[i]),i))
    else:candidates.sort(reverse=True)
    return sorted(required.union(candidates[:keep-len(required)]))

def hybrid_selected(length,reference_budget,nlayers,nkv,hd,importance):
    mandatory=set(range(min(8,length)))|set(range(max(0,length-64),length))
    candidates=[i for i in range(length) if i not in mandatory]
    candidates.sort(key=lambda i:(-float(importance[i]),i))
    base=len(mandatory)
    nchannels=2*nlayers*nkv*hd
    def estimated(high):
        rest=length-high
        groups,tail=divmod(rest,64)
        # INT2 packed bytes=16; metadata FP16 scale+offset=4 per group/channel
        # Remaining tail plus all high-importance positions stored fully FP16.
        return nchannels*(groups*(16+4)+2*(high+tail))+4*(high+tail)
    legal=[k for k in range(base,length+1) if estimated(k)<=reference_budget]
    if not legal:raise RuntimeError('INT2 hybrid cannot fit 72 FP16 safeguards')
    high=max(legal)
    selected=sorted(mandatory.union(candidates[:high-base]))
    return selected,estimated(high)

def policy_package(frozen,policy,budget,importance):
    nlayers=len(frozen);Hkv=frozen[0][0].shape[1]
    L=frozen[0][0].shape[-2];d=frozen[0][0].shape[-1]
    metadata={'fp_index_count':0,'selected_fp16_positions':[]}
    if policy=='fp16_full':
        return {'kind':'full','frozen':frozen,'actual_bytes':full_bytes(L,nlayers,Hkv,d)},metadata
    if policy in ('fp16_sink_recent','fp16_question'):
        keep=fp_budget_count(L,budget,nlayers,Hkv,d)
        chosen=choose_eviction(L,keep,importance,policy=='fp16_question')
        package=encode_eviction(frozen,chosen)
        metadata.update(selected_fp16_positions=chosen,fp_index_count=len(chosen),
                        fp16_positions=len(chosen))
    elif policy in ('int4_tokenwise','int4_channel_key'):
        package=encode_layers(frozen,layout=('tokenwise' if policy=='int4_tokenwise'
                                     else 'channel_key'),bits=4)
        metadata.update(fp16_positions=int(package['fidx'].numel()),
                        quantization_error=package['errors'])
    elif policy=='hybrid_fp16_int2':
        selected,predicted=hybrid_selected(L,budget,nlayers,Hkv,d,importance)
        package=encode_layers(frozen,layout='channel_key',bits=2,fp_selected=selected)
        metadata.update(selected_fp16_positions=package['fidx'].tolist(),
                         fp_index_count=int(package['fidx'].numel()),
                         high_priority_fp16=len(selected),
                         fp16_positions=int(package['fidx'].numel()),
                         expected_bytes=predicted,
                         quantization_error=package['errors'])
        if package['actual_bytes']!=predicted:raise RuntimeError(
              f'Actual hybrid serialized bytes {package["actual_bytes"]} != predicted {predicted}')
    else:raise ValueError(policy)
    if package['actual_bytes']>budget:
        raise RuntimeError(f'{policy} exceeded matched byte budget: '+
                           f'{package["actual_bytes"]} > {budget}')
    return package,metadata

def unpack_package(package):
    if package['kind']=='full':return fresh_cache(package['frozen'])
    if package['kind']=='eviction':
        return fresh_cache(frozen_from_cache(package['cache']))
    return decode_layers(package)

def answer_nll(model,package,suffix,abs_start,answer_ids):
    # Tokenwise next-token CE over a fixed teacher-forced five-digit answer.
    with torch.inference_mode():
        c=unpack_package(package)
        out=absolute_forward(model,suffix,c,abs_start)
        logits=out.logits[0,-1].float()
        loss=0.
        for j,tid in enumerate(answer_ids):
            lp=F.log_softmax(logits,dim=-1)
            loss-=float(lp[tid])
            if j<len(answer_ids)-1:
                token=torch.tensor([[tid]],device='cuda')
                logits=absolute_forward(model,token,c,abs_start+suffix.shape[1]+j).logits[0,-1].float()
    return loss/max(len(answer_ids),1)

def rollout(model,tokenizer,package,suffix,absolute_start,max_new_tokens,
            eos_token_id):
    c=unpack_package(package)
    peak0=torch.cuda.memory_allocated()
    t0=timestamp()
    with torch.inference_mode():
        out=absolute_forward(model,suffix,c,absolute_start)
        logits=out.logits[0,-1].float().detach()
        post_logits=logits.clone()
        prefill_suffix_secs=timestamp()-t0
        # Any newly appended question/decode entries remain FP16 until a group
        # is complete. When one crosses a 64-token boundary, requantize.
        last_encoded_length=package['length'] if package['kind']=='quant' else -1
        quantized_bytes_at_end=package['actual_bytes']
        encode_after_suffix=0.
        if package['kind']=='quant':
            # Repack once after the question suffix; existing blocks, residual,
            # and newly acquired question tokens are processed consistently.
            s=timestamp()
            fp_static=package['fidx'].tolist() if package['bits']==2 else []
            q=encode_layers(frozen_from_cache(c),package['layout'],package['bits'],
                            fp_selected=fp_static,measure_errors=False)
            encode_after_suffix=timestamp()-s
            quantized_bytes_at_end=q['actual_bytes']
            c=decode_layers(q)
            last_encoded_length=c.get_seq_length()
            del q
        generated=[];steps=[];repack_seconds=encode_after_suffix
        decode_start=timestamp()
        for step in range(max_new_tokens):
            tid=int(logits.argmax())
            generated.append(tid)
            if tid==eos_token_id:break
            token=torch.tensor([[tid]],device='cuda')
            out=absolute_forward(model,token,c,absolute_start+suffix.shape[1]+step)
            logits=out.logits[0,-1].float()
            if package['kind']=='quant':
                # End-to-end correctness: reprack at every step rather than
                # hiding packed→FP16 working cache cost.
                s=timestamp()
                high=package['fidx'].tolist() if package['bits']==2 else []
                p=encode_layers(frozen_from_cache(c),package['layout'],package['bits'],
                                fp_selected=high,measure_errors=False)
                quantized_bytes_at_end=p['actual_bytes']
                c=decode_layers(p)
                repack_seconds+=timestamp()-s
                del p
                last_encoded_length=c.get_seq_length()
        decode_seconds=timestamp()-decode_start
    return {'output_ids':generated,'generated_text':tokenizer.decode(
            generated,skip_special_tokens=True),
            'post_question_logits':post_logits,
            'suffix_forward_seconds':prefill_suffix_secs,
            'decode_seconds':decode_seconds,
            'packing_during_decode_seconds':repack_seconds,
            'serialized_bytes_after_decode':quantized_bytes_at_end,
            'peak_extra_working_cache_bytes':max(0,torch.cuda.max_memory_allocated()-peak0)}

def run_case(model,tok,row,revision,max_new_tokens):
    full,context_len,evidence,token_meta=template_split(tok,row)
    prefix=full[:,:context_len];suffix=full[:,context_len:]
    start=timestamp()
    with torch.inference_mode():
        original=model(input_ids=prefix,use_cache=True)
    context_prefill_sec=timestamp()-start
    frozen=frozen_from_cache(original.past_key_values)
    L=context_len;nlayers=len(frozen);Hkv=frozen[0][0].shape[1];d=frozen[0][0].shape[-1]
    reference_budget=theoretical_reference_bytes(L,nlayers,Hkv,d)
    start=timestamp()
    with torch.inference_mode():
        full_logits=model(input_ids=full,use_cache=False).logits[0,-1].float()
    fp16_direct_secs=timestamp()-start
    scoring_start=timestamp()
    importance,ref_suffix_logits=q_importance(model,suffix,L,frozen)
    scoring_seconds=timestamp()-scoring_start
    maxlogitdiff=float((full_logits-ref_suffix_logits).abs().max())
    if not math.isfinite(maxlogitdiff) or maxlogitdiff>.15:
        raise RuntimeError('C1 full-forward/split-prefill mismatch: '+
                           row['id']+f' err={maxlogitdiff}')
    # Explicit 100% FP16 eviction test, preserving every token in its place.
    hundred=encode_eviction(frozen,range(L))
    with torch.inference_mode():
        hundred_logits=absolute_forward(model,suffix,
                          fresh_cache(frozen_from_cache(hundred['cache'])),L).logits[0,-1].float()
    hundred_error=float((hundred_logits-ref_suffix_logits).abs().max())
    if hundred_error>.05:raise RuntimeError('C1 100% retention mismatch '+row['id'])
    if not torch.isfinite(ref_suffix_logits).all():raise RuntimeError('Nonfinite reference logits')
    code=str(row['code']).zfill(5)
    answer_tokens=tok.encode(code,add_special_tokens=False)
    if not answer_tokens:raise RuntimeError('Empty answer tokenization')
    evidence_set=set(evidence)
    results=[]
    ref_p=torch.softmax(ref_suffix_logits,dim=-1)
    ref_log=torch.log_softmax(ref_suffix_logits,dim=-1)
    for policy in POLICIES:
        torch.cuda.reset_peak_memory_stats()
        t0=timestamp()
        pkg,meta=policy_package(frozen,policy,reference_budget,importance)
        pack_elapsed=timestamp()-t0
        if policy=='int4_channel_key' and pkg['actual_bytes']!=reference_budget:
            raise RuntimeError('Physical INT4 baseline differs from reference budget')
        # Count evidence only after selecting. Never supply this mask to scores.
        selected=set(meta['selected_fp16_positions'])
        evidence_fraction=(1.0 if policy=='fp16_full' else
                           len(selected&evidence_set)/len(evidence_set) if selected else None)
        prediction=rollout(model,tok,pkg,suffix,L,max_new_tokens,tok.eos_token_id)
        answer_loss=answer_nll(model,pkg,suffix,L,answer_tokens)
        logits=prediction.pop('post_question_logits')
        if not torch.isfinite(logits).all():raise RuntimeError('Nonfinite logits '+policy)
        KL=float((ref_p*(ref_log-torch.log_softmax(logits,dim=-1))).sum())
        response=prediction.pop('generated_text')
        values=re.findall(r'(?<!\d)\d{5}(?!\d)',response)
        found=values[0] if values else None
        output={
            'id':row['id'],'method':policy,'position':row['position'],
            'distractors':row['distractors'],'target_tokens':row['target_tokens'],
            'correct_code':code,'prediction':found,'raw_response':response,
            'exact_match':int(found==code),
            'reference_answer_nll':answer_loss,'post_question_kl_from_fp16':max(0.,KL),
            'reference_logit_max_diff':maxlogitdiff,
            'hundred_percent_eviction_max_diff':hundred_error,
            'context_prefill_seconds':context_prefill_sec,
            'reference_direct_full_seconds':fp16_direct_secs,
            'selection_packing_seconds':pack_elapsed,
            'importance_scoring_seconds':(scoring_seconds if policy in
                       ('fp16_question','hybrid_fp16_int2') else 0.),
            'serialized_context_bytes':pkg['actual_bytes'],
            'matched_int4_reference_bytes':reference_budget,
            'fp16_original_context_bytes':full_bytes(L,nlayers,Hkv,d),
            'realized_fraction_full_fp16':pkg['actual_bytes']/full_bytes(L,nlayers,Hkv,d),
            'retained_evidence_fraction_fp16':evidence_fraction,
            'evidence_token_count':len(evidence),
            # Gold spans are attached ONLY to evaluation records, after scores and
            # selection have already been computed without oracle evidence.
            'evidence_token_indices':evidence,
            'gold_evidence_char_span':[row['evidence_char_start'],row['evidence_char_end']],
            'gold_evidence_text':row['evidence_text'],
            'method_metadata':{
             k:v for k,v in meta.items() if k!='selected_fp16_positions'},
            'selected_fp16_indices':meta['selected_fp16_positions'],
            'scoring_basis':'rotary Q-K FP32 SDPA-compatible manual weights; no gold input',
            'tokenization':token_meta,
            'model_revision':revision,
            **prediction}
        results.append(output)
        print('TASK2C',row['id'],policy,'EM',output['exact_match'],
          'packed',pkg['actual_bytes'],'budget',reference_budget,flush=True)
        del pkg
        gc.collect()
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--staff',type=pathlib.Path,required=True)
    p.add_argument('--lock',type=pathlib.Path,required=True)
    p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--max-new-tokens',type=int,default=16)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('Task2C requires a CUDA GPU')
    torch.manual_seed(6304)
    lock=json.loads(a.lock.read_text())['revisions']
    revision=lock['model_target']
    rows=records(a.staff/'data/kv_retrieval/kv_retrieval_cases.jsonl.gz')
    if len(rows)!=180:raise RuntimeError('Staff retrieval grid must have 180 prompts')
    grid=collections.Counter((r['target_tokens'],r['position'],r['distractors']) for r in rows)
    if len(grid)!=18 or any(v!=10 for v in grid.values()):raise RuntimeError('Unexpected retrieval factorial grid')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=revision,use_fast=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=revision,
        torch_dtype=torch.float16,attn_implementation='sdpa').eval().to('cuda')
    assert getattr(model.config,'num_key_value_heads',None)
    count=min(a.count,180-a.start)
    selected=rows[a.start:a.start+count]
    if a.smoke:selected=[rows[0],rows[90]]
    save(a.out/'protocol.json',{'model':MODEL,'revision':revision,
      'start':a.start,'count':len(selected),'smoke':a.smoke,'seed':6304,
      'methods':POLICIES,'size_model':'physically packed with 64-element groups',
      'fp16_safeguards':{'sink':8,'recent':64},'index_selection':'shared layers/heads',
      'precision':{'int4':4,'int2':2,'group_size':64,'rounding':'nearest-even',
       'metadata':'FP16 min/offset and FP16 scale, 4 bytes per group'},
      'question_marker':MARKER,'answer_extraction':'first standalone five digit code',
      'generation':'greedy','max_new_tokens':a.max_new_tokens,
      'scores':'Qwen SDPA q_proj forward hooks with FP32 rotary Q-K probabilities',
      'qwen_cache':'Transformers DynamicCache; physical cache_position, absolute position_ids',
      'device':torch.cuda.get_device_name(0),'transformers':__import__('transformers').__version__})
    out=a.out/'observations.jsonl'
    completed=[]
    with out.open('w',encoding='utf8') as f:
        for i,row in enumerate(selected):
            observations=run_case(model,tok,row,revision,a.max_new_tokens)
            if len(observations)!=6:raise RuntimeError('Missing a policy')
            for item in observations:
                f.write(json.dumps(item,default=str)+'\n')
            f.flush()
            completed.append(row['id'])
            print('RETRIEVAL CASES',i+1,'/',len(selected),flush=True)
    save(a.out/'completed.json',{'finished':True,'smoke':a.smoke,
       'start':a.start,'cases':len(completed),'observations':len(completed)*6,
       'case_ids':completed,'methods':POLICIES,'full_factorial_count':len(rows)})
    print('TASK2C RETRIEVAL COMPLETE',len(completed),flush=True)
if __name__=='__main__':main()
