"""Build a local, blinded two-alternative audit. No target fields in the reader copy."""
from pilot import load,save,records,digest,BUCKETS,ROOT
import random,re

def actions():
    return {i:re.findall(r'(?m)^\d+\. Action type: *([^;]+);',x['prompt'].split('</history>')[0])
            for b in BUCKETS for i,x in load('data/'+b+'.json').items()}

def build():
    d=records()
    a=actions()
    p=load('results/dense/predictions.json')['rows']
    flips=load('results/dense/evaluation.json')['flips']['B2_3']
    cases=sorted(flips['win']+flips['loss'])
    def top(i,m):
        return p[i]['preds'][m]['order'][0]
    pool={i for i in d if top(i,'A1_3')==top(i,'B2_3')}
    selected=cases.copy()
    for i in cases:
        j=min((j for j in pool if d[j][0]==d[i][0]),key=lambda j:(abs(len(d[i][3])-len(d[j][3])),digest((i+j).encode())))
        selected.append(j)
        pool.remove(j)
    rng=random.Random(20261222)
    rng.shuffle(selected)
    view=[];key={}
    for n,i in enumerate(selected,1):
        _,q,h,c=d[i]
        pair=[top(i,m) for m in ['A1_3','B2_3']]
        if pair[0]==pair[1]:
            pair[1]=next(t for t in p[i]['preds']['B0']['order'] if t!=pair[0])
        ix=sorted(set(sum((p[i]['preds'][m]['history'] for m in ['A1_3','B2_3']),[])))
        rng.shuffle(pair);rng.shuffle(ix)
        view.append(dict(case=n,q=q,L=c[pair[0]-1],R=c[pair[1]-1],
                         evidence=[f'{a[i][k-1]} | {h[k-1]}' for k in ix]))
        key[str(n)]=dict(id=i,discordant=i in cases,pair=pair,history=ix)
    assert len(key)==len(set(selected))==34
    save('results/r2/audit_key.json',key)
    save('results/r2/blind.json',view)
if __name__=='__main__':build()
