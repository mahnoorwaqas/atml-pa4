"""Fixed-budget MQAR training and held-out evaluation; never tune on test."""
from __future__ import annotations
import argparse,collections,gzip,json,math,os,pathlib,random,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from task2.mqar_model import MQARModel

EVAL_STEPS=(500,1000,1500,2000,3000,4500)
BASELINES=[
 ('dense',4,'mixed'),('dense',8,'mixed'),('dense',16,'mixed'),
 ('dense',16,'near'),
 ('local',4,'near'),('local',8,'near'),('local',16,'near'),
 ('local',16,'mixed'),
 ('linear',4,'mixed'),('linear',8,'mixed'),('linear',16,'mixed'),
 ('mixed_dilated',4,'mixed'),('mixed_dilated',16,'mixed')]
SEEDS=(6304,6305,6306)

def samples(records,device):
    return {
      'tokens':torch.tensor([r['tokens'] for r in records],device=device,dtype=torch.long),
      'query_positions':torch.tensor([r['query_positions'] for r in records],device=device,dtype=torch.long),
      'answers':torch.tensor([[y-128 for y in r['answer_ids']] for r in records],
           device=device,dtype=torch.long)}
def accuracy(model,records,device,override=None,batch=32):
    right=total=0;per_bin=collections.Counter();bin_total=collections.Counter()
    for i in range(0,len(records),batch):
        selected=records[i:i+batch];x=samples(selected,device)
        with torch.no_grad():
            predicted=model(x['tokens'],x['query_positions'],override).argmax(-1)
        correct=(predicted==x['answers']).cpu().tolist()
        for row,ex in zip(correct,selected):
            for good,d in zip(row,ex['distances']):
                b='0-31' if d<32 else '32-63' if d<64 else '64-127' if d<128 else '128-255'
                right+=int(good);total+=1;per_bin[b]+=int(good);bin_total[b]+=1
    return {'accuracy':right/max(total,1),'correct':right,'total':total,
        'by_distance':{b:{'accuracy':per_bin[b]/max(n,1),'n':n}for b,n in bin_total.items()}}

def read_gz(path):
    with gzip.open(path,'rt') as f:return [json.loads(x) for x in f if x.strip()]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--staff',type=pathlib.Path,required=True)
    p.add_argument('--out',type=pathlib.Path,required=True)
    p.add_argument('--architecture',choices=['dense','local','linear','mixed_dilated','intervention','selective'],required=True)
    p.add_argument('--k',type=int,choices=[4,8,16],required=True)
    p.add_argument('--regime',choices=['near','mixed'],required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--checkpoint',type=pathlib.Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    sys.path.insert(0,str(a.staff/'scripts'))
    from mqar_generator import make_example,validate
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    device='cuda'
    arch='linear' if a.architecture=='intervention' else a.architecture
    model=MQARModel(arch).to(device)
    params=model.parameters_count()
    if a.architecture=='selective':
        reference=MQARModel('linear').parameters_count()
        if abs(params-reference)/reference>.05:raise RuntimeError('B3 parameter budget exceeded')
        print('SELECTIVE_B3_PARAMETER_BUDGET',params,reference,(params/reference-1),flush=True)
    train_count=0 if a.eval_only else (3 if a.smoke else 4500)
    configs={'architecture':a.architecture,'underlying_architecture':arch,'K':a.k,
       'regime':a.regime,'seed':a.seed,'updates':train_count,'batch':32,
       'lr':.0008,'warmup':200,'decay_final_fraction':.15,'weight_decay':.01,
       'clip_grad':1.,'parameters':params,'device':torch.cuda.get_device_name(0),
       'torch':torch.__version__,'intervention':(
           'predeclared linear-ELU curriculum: near first 1500 steps, '
           'mixed from 1501 to 4500; no extra persistent state'
           if a.architecture=='intervention' else
           'Selectively gate each ELU+1 linear attention memory write using a learned per-head sigmoid, with unchanged recurrent state shape and mixed-regime 4500-step training.' if a.architecture=='selective' else None),
       'persistent_state_per_layer_bytes':(4*(32*32+32)*4 if arch in ('linear','selective') else None),
       'recurrent_state_dimensions':('4 heads x (32x32 KV + 32 normalization)' if arch in ('linear','selective') else None),
       'development_selection_rule':('Predeclared final 4500-step checkpoint; development evaluation only, no early stopping or hyperparameter selection.' if a.architecture=='selective' else None),
       'prediction_before_test':(
           'Curriculum may improve near retrieval early, but far retrieval may remain poor '
           'because ELU state capacity is unchanged.' if a.architecture=='intervention' else
           'Input-dependent per-head selective writes may reduce filler interference and improve K=16 mixed and far recall over identical ungated ELU+1 linear attention, but the state capacity remains unchanged.' if a.architecture=='selective' else None)}
    (a.out/'config.json').write_text(json.dumps(configs,indent=2)+'\n')
    if a.checkpoint:
        data=torch.load(a.checkpoint,map_location=device,weights_only=True)
        model.load_state_dict(data['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01)
    def learning_rate(t):
        if t<=200:return .0008*t/200
        return .0008*(1.-.85*(t-200)/(4500-200))
    # Use the supplied frozen development asset, not a reconstructed test stream.
    dev_all=read_gz(a.staff/'data/mqar/mqar_development.jsonl.gz')
    dev_cases={r:[row for row in dev_all if row['K']==a.k and row['regime']==r]
                for r in ('near','far','mixed')}
    assert all(len(records)==256 for records in dev_cases.values())
    if a.smoke:dev_cases={r:records[:16] for r,records in dev_cases.items()}
    curves=[]
    start=time.time()
    for step in range(1,train_count+1):
        mode=('near' if a.architecture=='intervention' and step<=1500 else a.regime)
        batch=[make_example('train',a.k,mode,(a.seed-6304)*10**7+(step-1)*32+j)
               for j in range(32)]
        x=samples(batch,device)
        model.train();optimizer.zero_grad(set_to_none=True)
        logits=model(x['tokens'],x['query_positions'])
        loss=F.cross_entropy(logits.reshape(-1,64),x['answers'].flatten())
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        lr=learning_rate(step)
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.step()
        if step==1 or step%100==0 or step in EVAL_STEPS or step==train_count:
            row={'update':step,'train_loss':float(loss.item()),'lr':lr,
                'train_runtime_seconds':time.time()-start}
            if step in EVAL_STEPS or step==train_count:
                model.eval()
                row['development']={r:accuracy(model,records,device)
                                    for r,records in dev_cases.items()}
            curves.append(row)
            with (a.out/'learning_curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print('B TRAIN',a.architecture,a.k,a.regime,a.seed,step,'/',train_count,
                  'loss',row['train_loss'],flush=True)
    if train_count:
        torch.save({'model':model.state_dict(),'config':configs},a.out/'final_checkpoint.pt')
    if a.smoke:
        (a.out/'completed.json').write_text(json.dumps({'finished':True,'smoke':True,
                    'updates':train_count,'params':params},indent=2))
        return
    # Only evaluate test once after all hyperparameters and model states are frozen.
    test_file=a.staff/'data/mqar/mqar_test.jsonl.gz'
    test=read_gz(test_file)
    by_regime=collections.defaultdict(list)
    for row in test:
        if row['K']==a.k:by_regime[row['regime']].append(row)
    assert set(by_regime)=={'near','far','mixed'}
    assert all(len(v)==1024 for v in by_regime.values())
    model.eval()
    result={r:accuracy(model,records,device) for r,records in by_regime.items()}
    if a.architecture=='dense':
        result['mask_at_test_only']={r:accuracy(model,records,device,override='local')
                                     for r,records in by_regime.items()}
    summary={'finished':True,'smoke':False,'updates':4500,'architecture':a.architecture,
          'k':a.k,'regime':a.regime,'seed':a.seed,'params':params,
          'train_runtime_seconds':time.time()-start,'test':result,
          'chance_label_space':1/64,'random_present_values':1/a.k,
          'loss_last':curves[-1]['train_loss']}
    (a.out/'completed.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('TASK2B COMPLETE',a.architecture,a.k,a.regime,a.seed,flush=True)
if __name__=='__main__':main()
