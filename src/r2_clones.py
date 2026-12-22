"""Frozen-model duplicate-exposure diagnostic. Gold labels are not used."""
from pilot import load,save,records,encode,sim,norm,digest,ROOT,chain,np,time
from r2_train import predict,MODELS
from pathlib import Path

def set_columns(cc):
    m=cc.copy()
    np.fill_diagonal(m,0.)
    avg=m.sum(1)/(len(m)-1)
    np.fill_diagonal(m,-np.inf)
    return np.stack((avg,m.max(1)),axis=1)

def run():
    start=time.perf_counter()
    d=records()
    archive=load('results/r2/features.json')
    rows=archive['rows']
    models=load('results/r2/models.json')['models']
    schemes=['group','bucket']
    orig={s:load('results/r2/'+s+'_predictions.json') for s in schemes}
    by_id={s:{i:fold['models'] for fold in models[s].values() for i in fold['validation']} for s in schemes}
    v=encode(chain.from_iterable([q]+h+c for b,q,h,c in d.values()),'dense')
    details={s:{} for s in schemes}
    for i,(_,_,_,c) in d.items():
        r=rows[i]
        if r['dup']:continue
        n=len(c);x=np.array(r['x']);cc=sim(v,c,c)
        assert np.allclose(set_columns(cc),x[:,4:6],atol=1e-10,rtol=0)
        changes={s:{m:[] for m in MODELS} for s in schemes}
        for s in schemes:
            for m,model in by_id[s][i].items():
                assert predict(model,x,r['tie'])==orig[s][i][m]
        for j in range(n):
            ids=list(range(n))+[j]
            aug=cc[np.ix_(ids,ids)]
            z=x.copy()
            z[:,4:6]=set_columns(aug)[:n]
            # Deduplicate before computing set features, retaining canonical first title.
            unique={}
            for pos,src in enumerate(ids):unique.setdefault(norm(c[src]),pos)
            ix=list(unique.values())
            assert len(ix)==n
            repaired=set_columns(aug[np.ix_(ix,ix)])
            assert np.allclose(repaired,x[:,4:6],atol=1e-10,rtol=0)
            for s in schemes:
                for m,model in by_id[s][i].items():
                    t=predict(model,z,r['tie'])[0]
                    if t!=orig[s][i][m][0]:
                        changes[s][m].append([j+1,t])
        for s in schemes:
            assert not changes[s]['Q']
            details[s][i]=dict(n=n,q2=orig[s][i]['Q'][1],changes=changes[s])
    reports={}
    for s,items in details.items():
        assert len(items)==252
        reports[s]={}
        for m in MODELS:
            cases=list(items.values())
            count=sum(bool(u['changes'][m]) for u in cases)
            uniform=float(np.mean([len(u['changes'][m])/u['n'] for u in cases]))
            q2=sum(any(j==u['q2'] for j,t in u['changes'][m]) for u in cases)
            switches=sum(len(u['changes'][m]) for u in cases)
            tocopy=sum(j==t for u in cases for j,t in u['changes'][m])
            reports[s][m]=dict(n=len(cases),any_change=count,uniform=uniform,q2_change=q2,
                                trials=sum(u['n'] for u in cases),switches=switches,to_copy=tocopy)
    meta=dict(seconds=time.perf_counter()-start,script=digest(Path(__file__).read_bytes()),
              models=digest((ROOT/'results/r2/models.json').read_bytes()))
    save('results/r2/clones.json',dict(meta=meta,report=reports,details=details))
    print(meta,reports)
if __name__=='__main__':run()
