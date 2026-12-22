"""Post-hoc sensitivity check. Same development records, no training or tuning."""
from pilot import *
from collections import defaultdict

def rotate(d,rng):
    other=np.arange(len(d))
    for b in BUCKETS:
        idx=rng.permutation([i for i,x in enumerate(d) if x[0]==b])
        other[idx]=np.roll(idx,int(rng.integers(1,len(idx))))
    assert np.all(other!=np.arange(len(d))) and len(set(other))==len(d)
    return other

def run():
    start=time.perf_counter()
    inp=records()
    d=list(inp.values())
    original=load('results/dense/predictions.json')['rows']
    vec=encode(chain.from_iterable([q]+h+c for b,q,h,c in d),'dense')
    qv=np.vstack([vec[q] for b,q,h,c in d])
    hv=[np.vstack([vec[t] for t in h]) for b,q,h,c in d]
    cv=[np.vstack([vec[t] for t in c]) for b,q,h,c in d]
    sims=qv@qv.T
    np.fill_diagonal(sims,-np.inf)
    near=np.argsort(-sims,axis=1)[:,:10]
    rng=np.random.default_rng(SEED)
    variants=defaultdict(list)
    for rep in range(100):
        shift=rotate(d,rng)
        nbr=near[np.arange(len(d)),rng.integers(0,10,len(d))]
        all_orders=defaultdict(list)
        for i,(ident,(b,q,h,c)) in enumerate(inp.items()):
            v=qv[i];C=cv[i];H=hv[i]
            qc=C@v;hc=H@C.T;qh=H@v
            def emit(name,mat,x):
                ix=np.argsort(-np.round(x,10),kind='stable')[:3]
                score=qc+mat[ix].mean(0)
                # Same tie-breaking as pilot. Rank against the original prompt only.
                ranks=np.argsort(-np.round(score,9),kind='stable')
                if np.any(np.diff(np.round(score[ranks],9))==0):
                    ranks=np.array(sorted(ranks,key=lambda j:(-round(float(score[j]),9),norm(c[j]),c[j])))
                if name in ('A1','B2'):
                    assert (ranks+1).tolist()==original[ident]['preds'][name+'_3']['order']
                all_orders[name].append(np.argsort(ranks)+1)
            if rep==0:
                emit('A1',hc,qh+np.ptp(hc,axis=1));emit('B2',hc,qh)
            emit('wrong_candidates',hc,qh+np.ptp(H@cv[shift[i]].T,axis=1))
            emit('random_history_rows',hc,rng.random(len(h)))
            for key,idx in [('rotate',shift[i]),('near',nbr[i])]:
                g=hv[idx]; m=g@C.T
                emit(key+'_A1',m,g@v+np.ptp(m,axis=1))
                emit(key+'_B2',m,g@v)
        for key,r in all_orders.items():variants[key].append(r)
    gold={i:x['answer'][0] for b in BUCKETS for i,x in load('data/'+b+'.json').items()}
    report={}
    for name,reps in variants.items():
        rr=np.array([[int(row[gold[i]-1]) for row,i in zip(trial,inp)] for trial in reps])
        def stats(z):
            return dict(mean=float(z.mean()),q025=float(np.quantile(z,.025)),q975=float(np.quantile(z,.975)),runs=z.tolist())
        report[name]=dict(hit1=stats((rr==1).mean(1)),mrr=stats((1/rr).mean(1)))
        print(name,[[round(m[k],5) for k in ('mean','q025','q975')] for m in report[name].values()])
    save('results/controls.json',dict(seed=SEED,seconds=time.perf_counter()-start,report=report,
         script=digest(Path(__file__).read_bytes()),pilot=digest((ROOT/'src/pilot.py').read_bytes())))
if __name__=='__main__':run()
