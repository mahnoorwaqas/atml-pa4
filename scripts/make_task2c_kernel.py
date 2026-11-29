"""Generate pinned, private Kaggle Task 2C eval or packing benchmark notebooks."""
import argparse,json,pathlib,re
p=argparse.ArgumentParser()
p.add_argument('--owner',required=True)
p.add_argument('--run-id',required=True)
p.add_argument('--sha',required=True)
p.add_argument('--source-lock',type=pathlib.Path,required=True)
p.add_argument('--mode',choices=('eval','systems'),required=True)
p.add_argument('--start',type=int,default=0)
p.add_argument('--count',type=int,default=30)
p.add_argument('--smoke',action='store_true')
p.add_argument('--output',type=pathlib.Path,required=True)
a=p.parse_args()
assert re.fullmatch(r'[0-9a-f]{40}',a.sha)
assert re.fullmatch(r'[a-z0-9-]+',a.owner)
if a.start<0 or a.count<1 or a.start+a.count>180:raise ValueError('Task 2C range')
slug=f'atml-t2c-{a.mode}-{a.start}-{"sm" if a.smoke else "full"}-{a.run_id}'
if len(slug)>50:raise ValueError('Kaggle slug >50: '+slug)
cfg={'sha':a.sha,'lock':json.loads(a.source_lock.read_text()),
     'mode':a.mode,'start':a.start,'count':a.count,'smoke':a.smoke,
     'staff_sha':'6a0a9ec9da7ef3d313ee3036cfec493886723644'}
source="""
import json,os,pathlib,subprocess,sys,traceback,time
cfg=json.loads(CONFIG)
root=pathlib.Path('/kaggle/working')
project=root/'atml-pa4';staff=root/'atml-pa4-datasets'
out=root/'task2c_results'
out.mkdir(parents=True,exist_ok=True)
manifest={'revision':cfg['sha'],'staff_revision':cfg['staff_sha'],
          'config':cfg,'commands':[]}
def run(command,cwd=None):
    print('RUN',command,flush=True)
    manifest['commands'].append(command)
    subprocess.run(command,check=True,cwd=cwd)
try:
    run(['git','clone','--depth','1','https://github.com/mahnoorwaqas/atml-pa4.git',str(project)])
    run(['git','fetch','--depth','1','origin',cfg['sha']],project)
    run(['git','checkout',cfg['sha']],project)
    run(['git','clone','--depth','1','https://github.com/AbDu11aHHH/atml-pa4-datasets.git',str(staff)])
    run(['git','fetch','--depth','1','origin',cfg['staff_sha']],staff)
    run(['git','checkout',cfg['staff_sha']],staff)
    run([sys.executable,'-m','pip','install','-q','transformers==4.57.1',
        'huggingface_hub==0.36.2','accelerate','safetensors','sentencepiece','numpy'],project)
    lock=out/'source_revisions.json'
    lock.write_text(json.dumps(cfg['lock'],indent=2)+'\\n')
    if cfg['mode']=='systems':
        args=[sys.executable,'-m','task2.kv_systems','--out',str(out/'systems')]
    else:
        args=[sys.executable,'-m','task2.kv_eval','--staff',str(staff),
           '--lock',str(lock),'--out',str(out/'retrieval'),
           '--start',str(cfg['start']),'--count',str(cfg['count'])]
    if cfg['smoke']:args.append('--smoke')
    run(args,project)
    manifest['finished']=True
except BaseException as exc:
    manifest.update(finished=False,error=repr(exc),traceback=traceback.format_exc())
    raise
finally:
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2,default=str)+'\\n')
"""
a.output.mkdir(parents=True,exist_ok=True)
nb={'cells':[{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],
             'source':('CONFIG = '+repr(json.dumps(cfg))+'\n'+source).splitlines(keepends=True)}],
    'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},
    'nbformat':4,'nbformat_minor':5}
meta={'id':a.owner+'/'+slug,'title':slug.replace('-',' '),'code_file':'kernel.ipynb',
  'language':'python','kernel_type':'notebook','is_private':True,'enable_gpu':True,
  'enable_internet':True,'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
(a.output/'kernel.ipynb').write_text(json.dumps(nb,indent=2)+'\n')
(a.output/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print('TASK2C KERNEL',meta['id'])
