"""Round 3 protocol. Train and validation file sets are explicit and disjoint."""
from pilot import ROOT,load,save,BUCKETS,records,parse,digest,norm,np,encode,sim,time,chain,tokens
from r2_train import fit,predict
from r2_clones import set_columns
from pathlib import Path
from collections import Counter
import re
VAL={'1101_1105':(275,368),'1106_1110':(369,522),'1116_1120':(523,587),'1121_1125':(588,852)}
OUT='results/r3/'
NAMES=('Q','SET','HIST','USET','UHIST')
def sha(path):
    return digest((ROOT/path).read_bytes())
def data_files():
    return {f'data/r3/{b}.json':sha(f'data/r3/{b}.json') for b in VAL}
def archive(name,obj):
    file=ROOT/OUT/name
    if file.exists():
        raise FileExistsError('Refusing to overwrite '+str(file))
    save(OUT+name,obj)
def collapsed(cc,c):
    keys=list(map(norm,c))
    reps={}
    for j,k in enumerate(keys):
        if k not in reps or c[j]<c[reps[k]]:reps[k]=j
    ids=[reps[k] for k in sorted(reps)]
    ix={keys[j]:a for a,j in enumerate(ids)}
    unique=set_columns(cc[np.ix_(ids,ids)]) if len(ids)>1 else np.zeros((1,2))
    return unique[[ix[k] for k in keys]]

def make_train():
    start=time.perf_counter()
    d=records()
    old=load('results/r2/features.json')
    for b in BUCKETS:assert old['meta']['data'][b]==sha('data/'+b+'.json')
    existing=load('results/r2/models.json')['models']['all_dev']
    models={k:existing[k] for k in ('Q','SET','HIST')}
    y={i:r['answer'][0]-1 for b in BUCKETS for i,r in load('data/'+b+'.json').items()}
    assert set(d)==set(y)==set(old['rows'])
    v=encode(chain.from_iterable([q]+h+c for b,q,h,c in d.values()),'dense')
    mats=[]
    for i,(_,_,_,c) in d.items():
        x=np.array(old['rows'][i]['x']);cc=sim(v,c,c)
        assert np.allclose(x[:,4:6],set_columns(cc),atol=1e-10,rtol=0)
        x[:,4:6]=collapsed(cc,c)
        mats.append(x)
    for m in ['SET','HIST']:models['U'+m]=fit(mats,[y[i] for i in d],models[m]['columns'])
    meta=dict(protocol=sha('reports/14-独立验证前冻结协议.md'),train=old['meta']['data'],
              original=sha('results/r2/models.json'),script=sha('src/r3_common.py'),seconds=time.perf_counter()-start)
    archive('models.json',dict(meta=meta,models=models))
    print(meta,flush=True)
if __name__=='__main__':make_train()
