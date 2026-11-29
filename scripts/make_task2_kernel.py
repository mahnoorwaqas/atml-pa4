"""Generate deterministic, private Task 2 Kaggle kernels with pinned course data."""
import argparse,json,pathlib,re
p=argparse.ArgumentParser()
p.add_argument('--owner',required=True)
p.add_argument('--run-id',required=True)
p.add_argument('--sha',required=True)
p.add_argument('--output',type=pathlib.Path,required=True)
p.add_argument('--part',choices=['a','b'],required=True)
p.add_argument('--architecture',default='dense')
p.add_argument('--k',type=int,default=4)
p.add_argument('--regime',default='mixed')
p.add_argument('--seed',type=int,default=6304)
p.add_argument('--smoke',action='store_true')
a=p.parse_args()
assert re.fullmatch('[0-9a-f]{40}',a.sha)
assert re.fullmatch('[a-z0-9-]+',a.owner)
short_arch={'mixed_dilated':'dil','intervention':'curr','selective':'sel'}.get(a.architecture,a.architecture)
slug=(f'atml-t2-{a.part}-{short_arch}-{a.k}-{a.regime}-{a.seed}-'
      f'{"s" if a.smoke else "f"}-{a.run_id}')
if len(slug)>50:raise ValueError(slug)
cfg=vars(a).copy()
cfg['output']=None
cfg['staff_revision']='6a0a9ec9da7ef3d313ee3036cfec493886723644'
source="""
import json,pathlib,subprocess,sys,traceback
cfg=json.loads(CONFIG)
root=pathlib.Path('/kaggle/working')
project=root/'atml-pa4'
staff=root/'atml-pa4-datasets'
out=root/'task2_results'
out.mkdir(parents=True,exist_ok=True)
manifest={'part':cfg['part'],'code_revision':cfg['sha'],
 'staff_revision':cfg['staff_revision'],'config':cfg,'commands':[]}
def cmd(args,cwd=None):
    print('RUN',args,flush=True)
    manifest['commands'].append(args)
    subprocess.run(args,check=True,cwd=cwd)
try:
    cmd(['git','clone','--depth','1','https://github.com/mahnoorwaqas/atml-pa4.git',str(project)])
    cmd(['git','fetch','--depth','1','origin',cfg['sha']],project)
    cmd(['git','checkout',cfg['sha']],project)
    cmd(['git','clone','--depth','1','https://github.com/AbDu11aHHH/atml-pa4-datasets.git',str(staff)])
    cmd(['git','fetch','--depth','1','origin',cfg['staff_revision']],staff)
    cmd(['git','checkout',cfg['staff_revision']],staff)
    cmd([sys.executable,'-m','pip','install','--quiet','numpy'],project)
    if cfg['part']=='a':
        args=[sys.executable,'-m','task2.benchmark_a','--out',str(out/'attention')]
        if cfg['smoke']:args+=['--smoke']
    else:
        args=[sys.executable,'-m','task2.train_b','--staff',str(staff),
            '--out',str(out/'mqar'),'--architecture',cfg['architecture'],
            '--k',str(cfg['k']),'--regime',cfg['regime'],
            '--seed',str(cfg['seed'])]
        if cfg['smoke']:args+=['--smoke']
    cmd(args,project)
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
     'language':'python','kernel_type':'notebook','is_private':True,
     'enable_gpu':True,'enable_internet':True,'dataset_sources':[],
     'competition_sources':[],'kernel_sources':[]}
(a.output/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
(a.output/'kernel.ipynb').write_text(json.dumps(nb,indent=2)+'\n')
print(meta['id'])
