"""Feature 036 whole-model decode: native C kernel vs numpy dim2, Pythia-410m artifact 033 (models outside Git). OMP_NUM_THREADS=2."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, feature030 as F30, feature027 as F, feature029 as F29
from feature036 import Native
M=Path.home()/'workspace/hpsi/models/pythia-410m-deduped'
A=Path.home()/'workspace/hpsi/models/pythia-410m-artifacts-033-work/artifact410-033'
cfg=json.loads((M/'config.json').read_text()); names=F29.linear_names(cfg)
reps,_=F30.load_artifact(A,'dim2'); W=F30.load_mmap(M/'model.safetensors',skip=names)
enc,dec=F.make_tokenizer(json.loads((M/'tokenizer.json').read_text()))
prompt=np.array(enc(F.EVAL)[:16])
nat={k:Native(r) for k,r in reps.items()}
def lin_nat(name,x):
    return nat[name](np.ascontiguousarray(x,np.float32))+W[name[:-7]+'.bias']
lin_np=F30.make_linear('dim2',W,reps)
for label,lin in [('numpy',lin_np),('native',lin_nat)]:
    F30.greedy_decode(cfg,W,lin,prompt[:4],2)
rows={}
for rnd in range(2):
  for label,lin in [('numpy',lin_np),('native',lin_nat)] if rnd==0 else [('native',lin_nat),('numpy',lin_np)]:
    gen,ps,ds=F30.greedy_decode(cfg,W,lin,prompt,32)
    rows.setdefault(label,[]).append(dict(round=rnd,decode_s=ds,tok_s=32/ds,ms_tok=1000*ds/32,prompt_s=ps,ids=gen))
    print(label,rnd,round(ds,2),'s',round(32/ds,3),'tok/s',flush=True)
print('IDS_MATCH',rows['numpy'][0]['ids']==rows['native'][0]['ids']==rows['native'][1]['ids'])
print('TEXT',dec(rows['native'][0]['ids']))
print('RESULT_JSON',json.dumps(rows))
