"""Private Task 2C primary paired analysis: all 180 staff cases, 6 policies and systems.

Rejects missing IDs/duplicates and computes 2,000 prompt-paired bootstrap resamples.
"""
from __future__ import annotations
import argparse,collections,json,math,os,pathlib,statistics
import numpy as np
from huggingface_hub import HfApi,hf_hub_download

POLICIES=('fp16_full','fp16_sink_recent','fp16_question',
          'int4_tokenwise','int4_channel_key','hybrid_fp16_int2')
METRICS=('exact_match','reference_answer_nll','post_question_kl_from_fp16',
         'serialized_context_bytes','realized_fraction_full_fp16',
         'context_prefill_seconds','selection_packing_seconds','suffix_forward_seconds',
         'decode_seconds','packing_during_decode_seconds',
         'peak_extra_working_cache_bytes')
def read_jsonl(path):
    with open(path,encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]
def mean(rows,metric):
    vals=[r[metric] for r in rows if r.get(metric) is not None]
    return float(np.mean(vals)) if vals else None
def ci(values,seed=6304):
    if not values:raise RuntimeError('empty bootstrap data')
    a=np.asarray(values,float)
    rng=np.random.default_rng(seed)
    sample=a[rng.integers(0,len(a),size=(2000,len(a)))]
    return list(map(float,np.quantile(sample.mean(axis=1),[.025,.975])))
def summary(rows):
    return {'n':len(rows),**{m:mean(rows,m) for m in METRICS},
            'retained_evidence_fraction_fp16':mean(rows,'retained_evidence_fraction_fp16')}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-id',required=True)
    p.add_argument('--out',type=pathlib.Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    token=os.environ['HF_TOKEN'];repo='mahnoorwaqas/atml-pa4-results'
    api=HfApi(token=token)
    assert api.repo_info(repo,repo_type='dataset').private
    prefix=f'task2/kv_cache/full/github-run-{args.run_id}/'
    rows=[]
    for start in (0,30,60,90,120,150):
        base=prefix+f'retrieval-shard-{start:03d}/'
        done=json.load(open(hf_hub_download(repo_id=repo,repo_type='dataset',
             filename=base+'completed.json',token=token)))
        assert done['finished'] and done['start']==start and done['cases']==30
        shard=read_jsonl(hf_hub_download(repo_id=repo,repo_type='dataset',
             filename=base+'observations.jsonl',token=token))
        assert len(shard)==180
        rows.extend(shard)
    assert len(rows)==1080
    systembase=prefix+'systems/'
    done=json.load(open(hf_hub_download(repo_id=repo,repo_type='dataset',
                       filename=systembase+'completed.json',token=token)))
    assert done['finished'] and done['conditions']==12
    system=read_jsonl(hf_hub_download(repo_id=repo,repo_type='dataset',
                       filename=systembase+'cache_systems.jsonl',token=token))
    assert len(system)==12
    paired=collections.defaultdict(dict)
    for row in rows:
        key=(row['id'],row['method'])
        if row['method'] in paired[row['id']]:raise RuntimeError('Duplicate case/method '+str(key))
        paired[row['id']][row['method']]=row
    assert len(paired)==180
    assert all(set(group)==set(POLICIES) for group in paired.values())
    for key,group in paired.items():
        assert len({v['correct_code'] for v in group.values()})==1
        assert len({v['matched_int4_reference_bytes'] for v in group.values()})==1
        assert len({v['tokenization']['actual_tokens'] for v in group.values()})==1
        assert all(g['reference_logit_max_diff']<=.15 for g in group.values())
        assert all(g['hundred_percent_eviction_max_diff']<=.05 for g in group.values())
        assert all(group[m]['serialized_context_bytes']<=group[m]['matched_int4_reference_bytes']
                   for m in POLICIES if m!='fp16_full')
    cases=list(paired)
    results={'run_id':args.run_id,'n_prompts':len(cases),
             'methods':{},'paired_accuracy_differences':{},'factor_grid':{},
             'systems':system,
             'statistical_method':'2000 paired bootstrap resamples of 180 case IDs, fixed seed 6304'}
    by_method={m:[paired[pid][m] for pid in cases] for m in POLICIES}
    for method,items in by_method.items():
        result=summary(items)
        refcorrect=[r for r in items if paired[r['id']]['fp16_full']['exact_match']]
        result['accuracy_given_reference_correct']=(mean(refcorrect,'exact_match')
              if refcorrect else None)
        result['reference_correct_denominator']=len(refcorrect)
        results['methods'][method]=result
    for a,b in [('fp16_sink_recent','int4_channel_key'),
                ('fp16_question','int4_channel_key'),
                ('int4_tokenwise','int4_channel_key'),
                ('hybrid_fp16_int2','int4_channel_key'),
                ('hybrid_fp16_int2','fp16_question'),
                ('fp16_question','fp16_sink_recent')]:
        values=[paired[pid][a]['exact_match']-paired[pid][b]['exact_match']
                for pid in cases]
        results['paired_accuracy_differences'][a+' minus '+b]={
          'mean_accuracy_difference':float(np.mean(values)),
          'paired_95pct_bootstrap_ci':ci(values,6304+len(a)+len(b)),
          'n_paired_prompts':len(values)}
    for factor in ('target_tokens','position','distractors'):
        levels=sorted({paired[pid]['fp16_full'][factor] for pid in cases})
        results['factor_grid'][factor]={
          str(level):{m:summary([r for r in by_method[m] if r[factor]==level])
                      for m in POLICIES} for level in levels}
    lines=['# Task 2C — matched-INT4 KV retention and quantization','',
       'Qwen2.5-1.5B-Instruct; 180 immutable staff cases, one fixed per-case actual INT4 channel-key reference budget; six identical greedy-decoding policies.',
       'All accuracy differences are paired by prompt; 95% intervals use 2,000 fixed-seed prompt-level bootstrap samples.',
       '',
       '| Cache policy | Accuracy | Accuracy given FP16 correct | Mean reference-code NLL/token | Post-question KL | FP16 evidence retained | Mean serialized bytes | Fraction FP16 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in POLICIES:
        d=results['methods'][m]
        fmt=lambda v: ('—' if v is None else f'{v:.3f}')
        lines.append(f'| {m} | {fmt(d["exact_match"])} | {fmt(d["accuracy_given_reference_correct"])} | {fmt(d["reference_answer_nll"])} | {fmt(d["post_question_kl_from_fp16"])} | {fmt(d["retained_evidence_fraction_fp16"])} | {d["serialized_context_bytes"]:.0f} | {d["realized_fraction_full_fp16"]:.3f} |')
    lines+=['','## Paired principal accuracy differences','',
       '| Comparison | Δ accuracy | 95% paired bootstrap CI |',
       '|---|---:|---|']
    for label,item in results['paired_accuracy_differences'].items():
        lo,hi=item['paired_95pct_bootstrap_ci']
        lines.append(f'| {label} | {item["mean_accuracy_difference"]:+.3f} | [{lo:+.3f}, {hi:+.3f}] |')
    lines+=['','## Factorial grid diagnostics','',
        'Each individual cell of length × position × distractors has 10 prompts; treat these as descriptive, not powered hypothesis tests.']
    for factor,levels in results['factor_grid'].items():
        lines+=['',f'### {factor}','',
          '| Level | N per policy | FP16 | Sink/recent | Question aware | INT4 tokenwise | INT4 channel-key | Hybrid |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
        for level,group in levels.items():
            cells=[group[m]['exact_match'] for m in POLICIES]
            lines.append('| '+str(level)+' | '+str(group['fp16_full']['n'])+' | '+
                    ' | '.join(f'{v:.3f}' for v in cells)+' |')
    lines+=['','## Systems and processing costs','',
      '| Batch | Length | Layout | Bits | Pack median ms | Unpack median ms | Decode-step including unpack median ms | FP16 decode step ms | Serialized bytes |',
      '|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for x in system:
        lines.append(f'| {x["batch"]} | {x["context_tokens"]} | {x["layout"]} | {x["bits"]} | {x["encode"]["median_ms"]:.3f} | {x["decode"]["median_ms"]:.3f} | {x["decode_step_including_unpack"]["median_ms"]:.3f} | {x["fp16_matched_shape_decode_step"]["median_ms"]:.3f} | {x["actual_serialized_bytes"]} |')
    lines+=['','**Interpretation:** Packed serialized bytes are not live allocated GPU memory: regular SDPA requires an unpacked working cache, and reconstruction/selection creates additional GPU tensors. FP16 full prefill cost is shared across policies, so smaller post-prefill cache storage does not reduce peak prefill allocation.','',
       'All question-aware scores come from Qwen SDPA-compatible rotary query/key projections, not from the staff answer or evidence coordinates.']
    aligned=[]
    # One deterministic fixed case from each length × evidence-position cell.
    # The masks use gold positions only for retrospective visualization.
    for length in (2048,4096):
        for position in ('start','middle','end'):
            candidates=[pid for pid in cases if (
              paired[pid]['fp16_full']['target_tokens']==length and
              paired[pid]['fp16_full']['position']==position and
              paired[pid]['fp16_full']['distractors']==0)]
            pid=sorted(candidates)[0]
            ref=paired[pid]['fp16_full']
            e=set(ref.get('evidence_token_indices',[]))
            L=ref['tokenization']['context_tokens']
            panels={}
            for method in POLICIES:
                row=paired[pid][method]
                selected=(set(range(L)) if method=='fp16_full'
                          else set(row['selected_fp16_indices']))
                bins=[]
                for b in range(64):
                    lo=b*L//64;hi=(b+1)*L//64
                    has_e=any(lo<=x<hi for x in e)
                    has_s=any(lo<=x<hi for x in selected)
                    bins.append('*' if has_e and has_s else
                                'E' if has_e else '#' if has_s else '.')
                panels[method]={'correct':bool(row['exact_match']),
                     'prediction':row['prediction'],'raw_response':row['raw_response'],
                     'fp16_selected_positions':len(selected),
                     'selected_positions':sorted(selected) if method!='fp16_full' else [],
                     'selection_mask_64_buckets':''.join(bins)}
            aligned.append({'case_id':pid,'context_tokens':L,
                'target_tokens':length,'position':position,
                'gold_code':ref['correct_code'],
                'gold_evidence_token_indices':sorted(e),
                'gold_evidence_char_span':ref.get('gold_evidence_char_span'),
                'gold_evidence_text':ref.get('gold_evidence_text'),
                'policies':panels})
    results['aligned_examples']=aligned
    lines+=['','## Fixed aligned output and evidence-mask diagnostics','',
      'Mask alphabet: `E` = evidence with no FP16 retention, `#` = FP16 retained, `*` = overlap, `.` = neither. A quantized cache still stores `E` at low precision. 64 buckets summarize the original token axis.','']
    for ex in aligned:
        lines+=['',f'### {ex["case_id"]} — {ex["target_tokens"]} nominal tokens, {ex["position"]}',
          f'Gold: {ex["gold_code"]}; evidence token indices: {ex["gold_evidence_token_indices"]}']
        for method,panel in ex['policies'].items():
            lines.append(f'- {method}: extracted={panel["prediction"]}; exact={panel["correct"]}; FP16={panel["fp16_selected_positions"]}')
            lines.append('  `'+panel['selection_mask_64_buckets']+'`')
    (args.out/'task2c_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    (args.out/'task2c_summary.md').write_text('\n'.join(lines)+'\n')
    print('Verified 180/180 cases, 1080 policy observations and 12 systems conditions')
if __name__=='__main__':main()
