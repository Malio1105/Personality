"""Grouped cross-fitting of local listwise logistic rankers. CPU only."""
from pilot import load,save,ROOT,BUCKETS,digest,np,time
from pathlib import Path
from evaluate import ci
import platform
REG=.05
MODELS={'Q':[0,1,2,3],'SET':list(range(6)),'HIST':list(range(9)),
        'DIFF':list(range(6))+[9,10,11],'ACT':list(range(9))+[12,13]}
COMPARE=[('HIST','SET'),('DIFF','HIST'),('ACT','HIST'),('SET','Q'),('HIST','B2'),('SET','B2')]
def groups(rows):
    # Connected components enforce both query and full-history exclusion.
    roots={}
    def root(k):
        roots.setdefault(k,k)
        if roots[k]!=k: roots[k]=root(roots[k])
        return roots[k]
    for r in rows.values():
        u,v=root('q'+r['qid']),root('h'+r['hid'])
        roots[v]=u
    return {i:root('q'+r['qid']) for i,r in rows.items()}

def split(rows,g,scheme):
    if scheme=='group':
        keys=sorted(set(g.values()),key=lambda z:digest(('r2:'+z).encode()))
        fold={k:str(j%5) for j,k in enumerate(keys)}
        assign={i:fold[g[i]] for i in rows}
    else:assign={i:r['bucket'] for i,r in rows.items()}
    for f in sorted(set(assign.values())):
        val=[i for i in rows if assign[i]==f]
        excluded={g[i] for i in val}
        train=[i for i in rows if g[i] not in excluded]
        yield f,train,val

def fit(mats,labels,cols):
    scale=np.concatenate([m[:,cols] for m in mats]).std(0)
    scale[scale<1e-10]=1.
    # Per-list centering is invariant under the softmax.
    lens=np.array([len(m) for m in mats])
    idx=np.repeat(np.arange(len(mats)),lens)
    starts=np.r_[0,np.cumsum(lens)[:-1]]
    X=np.concatenate([m[:,cols]-m[:,cols].mean(0) for m in mats])/scale
    target=starts+np.asarray(labels)
    n=len(mats)
    def calc(w):
        raw=X@w
        z=raw-np.maximum.reduceat(raw,starts)[idx]
        ez=np.exp(z); denom=np.add.reduceat(ez,starts)
        p=ez/denom[idx]
        loss=(np.log(denom)-z[target]).mean()+REG*(w@w)/2
        means=np.add.reduceat(X*p[:,None],starts,axis=0)
        grad=(means-X[target]).mean(0)+REG*w
        hess=(X.T@(X*p[:,None])-means.T@means)/n+REG*np.eye(len(w))
        return float(loss),grad,hess
    w=np.zeros(len(cols));curve=[]
    for _ in range(40):
        loss,grad,hess=calc(w)
        curve.append(loss)
        if np.linalg.norm(grad)<1e-8: break
        direction=np.linalg.solve(hess,grad)
        step=1.
        while calc(w-step*direction)[0]>loss-1e-4*step*float(grad@direction):
            step*=.5
            if step<1e-10: raise ArithmeticError('line search failed')
        w-=step*direction
    error=float(np.linalg.norm(calc(w)[1]))
    assert error<1e-6
    return dict(columns=cols,scale=scale.tolist(),weight=w.tolist(),loss=curve,grad=error)

def predict(model,x,tie):
    s=(x[:,model['columns']]/np.asarray(model['scale']))@np.asarray(model['weight'])
    return [int(j)+1 for j in sorted(range(len(x)),key=lambda j:(-round(float(s[j]),10),tie[j]))]

def statistics(pred,gold,group,keys):
    ids=list(pred)
    r={m:np.array([pred[i][m].index(gold[i])+1 for i in ids]) for m in pred[ids[0]]}
    h={m:x==1 for m,x in r.items()}
    paired=ci([group[i] for i in ids])
    metrics={m:dict(count=int(sum(h[m])),hit1=float(h[m].mean()),hit3=float((v<=3).mean()),
                    mrr=float((1/v).mean())) for m,v in r.items()}
    diffs={a+'-'+b:paired(h[a],h[b]) for a,b in COMPARE}
    slices={}
    for k,sub in keys.items():
        mask=np.array([i in sub for i in ids])
        slices[k]=dict(n=int(mask.sum()),hits={m:int(y[mask].sum()) for m,y in h.items()})
    return dict(metrics=metrics,paired=diffs,slices=slices)

def main():
    start=time.perf_counter()
    f=load('results/r2/features.json')
    rows=f['rows']
    assert f['meta']['script']==digest((ROOT/'src/r2_features.py').read_bytes())
    g=groups(rows)
    for b in BUCKETS:
        assert digest((ROOT/'data'/(b+'.json')).read_bytes())==f['meta']['data'][b]
    gold={i:x['answer'][0] for b in BUCKETS for i,x in load('data/'+b+'.json').items()}
    assert set(rows)==set(gold)
    xs={i:np.asarray(r['x']) for i,r in rows.items()}
    base=load('results/dense/predictions.json')['rows']
    def train(ids):
        return {name:fit([xs[i] for i in ids],[gold[i]-1 for i in ids],cols) for name,cols in MODELS.items()}
    logs={};reports={}
    for scheme in ['group','bucket']:
        preds={};logs[scheme]={};keys={'clean':{i for i in rows if not rows[i]['dup']}}
        for k,tr,va in split(rows,g,scheme):
            assert not ({g[i] for i in tr}&{g[i] for i in va})
            models=train(tr)
            keys[k]=set(va)
            logs[scheme][k]=dict(train=tr,validation=va,models=models)
            for i in va:
                assert i not in preds
                preds[i]={key:predict(m,xs[i],rows[i]['tie']) for key,m in models.items()}
                preds[i]['B2']=base[i]['preds']['B2_3']['order']
        assert set(preds)==set(rows)
        save('results/r2/'+scheme+'_predictions.json',preds)
        reports[scheme]=statistics(preds,gold,g,keys)
        print(scheme,reports[scheme]['metrics'],reports[scheme]['paired']['HIST-SET'])
    logs['all_dev']=train(list(rows))
    save('results/r2/models.json',dict(models=logs,groups=g,features=f['meta']['columns'],reg=REG))
    meta=dict(python=platform.python_version(),numpy=np.__version__,seconds=time.perf_counter()-start,
              script=digest(Path(__file__).read_bytes()),features=digest((ROOT/'results/r2/features.json').read_bytes()),
              sets=len(set(g.values())),n=len(rows))
    save('results/r2/scores.json',dict(meta=meta,**reports))
    print(meta)
if __name__=='__main__':main()
