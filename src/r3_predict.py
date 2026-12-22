"""Frozen rankers, original candidates only. This stage never indexes a gold field."""
from r3_common import *
from r3_encode import validation,vectors
from r2_features import features
from itertools import combinations
def paired_other(i,d):
    ids=[k for k in d if d[k][0]==d[i][0]]
    pos=ids.index(i)
    titles=set(map(norm,d[i][3]))
    for k in ids[pos+1:]+ids[:pos]:
        if norm(d[k][1])==norm(d[i][1]):continue
        for j,c in enumerate(d[k][3]):
            if norm(c) not in titles:return k,j,c
    raise ValueError('No comparator')

def profile(c):
    words=[set(tokens(t)) for t in c]
    nums=[set(re.findall(r'\d+(?:\.\d+)?',t)) for t in c]
    return [[j+1,k+1] for j,k in combinations(range(len(c)),2) if nums[j] and nums[k]
            and nums[j]!=nums[k] and len(words[j]&words[k])>=.70*len(words[j]|words[k])]

def rerank(model,x,tie):
    raw=x[:,model['columns']]@ (np.asarray(model['weight'])/np.asarray(model['scale']))
    order=predict(model,x,tie)
    return order,int(abs(raw[order[0]-1]-raw[order[1]-1])<1e-10)

def calculate(i,d,v,p,lex,models,clean):
    b,q,h,c=d[i]
    n=len(c);tie=[digest(norm(t).encode()) for t in c]
    x,hsel=features(q,h,c,['unused']*len(h),v,lex)
    rev,_=features(q,h,c[::-1],['unused']*len(h),v,lex)
    assert np.allclose(x,rev[::-1],rtol=0,atol=1e-10)
    cc=sim(v,c,c)
    u=x.copy(); u[:,4:6]=collapsed(cc,c)
    assert np.allclose(u[:,4:6],collapsed(cc[::-1,::-1],c[::-1])[::-1],atol=1e-10,rtol=0)
    out=dict(base={},tied={},hist=hsel['B2'],quantity_pairs=profile(c))
    for k,m in models.items():
        z=u if k.startswith('U') else x
        out['base'][k],out['tied'][k]=rerank(m,z,tie)
        if clean:
            assert out['base'][k]==[n+1-a for a in predict(m,z[::-1],tie[::-1])]
    if not clean:return out
    other,pos,item=paired_other(i,d)
    out['other']=[other,pos+1]
    out['similarity']=[float(v[t]@p['Product: '+t]) for t in c]
    vv=np.vstack([v[t] for t in c])
    for variant,items in [('copy',[(t,v[t]) for t in c]),('prefix',[('Product: '+t,p['Product: '+t]) for t in c]),('foreign',[(item,v[item])])]:
        orders={k:[] for k in NAMES}
        for t,vec in items:
            r=vv@vec
            aug=np.empty((n+1,n+1));aug[:n,:n]=cc
            aug[:n,n]=r;aug[n,:n]=r;aug[n,n]=vec@vec
            ordinary=x.copy();ordinary[:,4:6]=set_columns(aug)[:n]
            grouped=x.copy();grouped[:,4:6]=collapsed(aug,c+[t])[:n]
            for k,m in models.items():
                rank=predict(m,grouped if k.startswith('U') else ordinary,tie)
                if k=='Q' or (variant=='copy' and k.startswith('U')):
                    assert rank==out['base'][k]
                orders[k].append(rank)
        out[variant]=orders
    return out
def main():
    start=time.perf_counter()
    d=validation();v,p=vectors(d);lex=encode(v.keys(),'bow')
    split=load(OUT+'partition.json')
    assert split['meta']['model']==sha(OUT+'models.json')
    models=load(OUT+'models.json')['models']
    assert all(max(m['columns'])<9 for m in models.values())
    output={}
    for i in d:
        r=split['rows'][i]
        output[i]=calculate(i,d,v,p,lex,models,not (r['dup'] or r['blank']))
    meta=dict(seconds=time.perf_counter()-start,split=sha(OUT+'partition.json'),vectors=sha(OUT+'vectors.json'),
              models=sha(OUT+'models.json'),script=sha('src/r3_predict.py'))
    archive('predictions.json',dict(meta=meta,rows=output))
    print(meta,'lists',len(output),'copies',sum(len(r.get('similarity',[])) for r in output.values()))
if __name__=='__main__':main()
