"""Post-hoc sensitivity to surface overlap, with donor-symmetric sample budgets."""
from math import comb
from r5_audit import load,write,sha,np,norm,time
from r5_prepare import read_new
from r5_score import gold_map
from r5_cross_score import contrast
from pilot import tokens
from functools import lru_cache

PROTOCOL='reports/31-新桶结果与表面重合排查.md'
NAMES=['unmatched','matched','no_exact','no_near','no_shared_word']


@lru_cache(None)
def weights(n,k):
    assert 1<=k<=n
    return np.array([comb(j,k-1)/comb(n,k) for j in range(k-1,n)])


def expected(x,k):
    if len(x)==k:return float(max(x))
    return float(np.sort(x)[k-1:]@weights(len(x),k))


def block(g,d,v,y):
    ids=g['ids']
    n=len(ids)
    out=[]
    count=kept=0
    removed=np.zeros(4);compared=0
    budget=[]
    for row,i in enumerate(ids):
        q=set(tokens(d[i][1]))
        c=d[i][3]
        histories=[d[j][2] for j in ids]
        hx=[[set(tokens(t))-q for t in h] for h in histories]
        hn=[[norm(t) for t in h] for h in histories]
        cv=np.stack([v[i][t] for t in c])
        sims=[cv@np.stack([v[i][t] for t in h]).T for h in histories]
        scores=[]
        for j,title in enumerate(c):
            if j==y[i]:continue
            count+=1
            name=norm(title)
            a=set(tokens(title))-q
            columns=[[] for _ in range(4)]
            for donor,sim in enumerate(sims):
                z=sim[j]
                exact=np.array([w==name for w in hn[donor]])
                inter=np.array([len(a&s) for s in hx[donor]])
                union=np.array([len(a|s) for s in hx[donor]])
                near=exact | ((union>0)&(2*inter>=union))
                shared=exact | (inter>0)
                for k,t in enumerate([z,z[~exact],z[~near],z[~shared]]):
                    columns[k].append(t)
                    removed[k]+=len(z)-len(t)
                compared+=len(z)
            sizes=[min(map(len,col)) for col in columns]
            if not min(sizes):continue
            budget.append(sizes)
            kept+=1
            a0=[float(max(z)) for z in columns[0]]
            np.testing.assert_allclose(a0,np.asarray(g['rows'][row]['scores']['full'])[:,j],atol=1e-10)
            conditions=[a0]+[[expected(z,k) for z in col] for col,k in zip(columns,sizes)]
            scores.append(np.array(conditions).T)
        if not scores:return None
        out.append(np.mean(scores,axis=0))
    return np.stack(out),count,kept,removed,compared,budget


def run():
    start=time.perf_counter()
    d,p,vec=read_new()
    y,_=gold_map(p)
    raw=load('results/r5/new_predictions.json')
    rows=[block(g,d,vec,y) for g in raw['blocks']]
    ok=[r for r in rows if r is not None]
    diffs=np.stack([contrast(m,np.arange(len(m))) for m,*_ in ok])
    rng=np.random.default_rng(20261224)
    boot=diffs[rng.integers(len(ok),size=(10000,len(ok)))].mean(1)
    table={}
    for j,k in enumerate(NAMES):
        table[k]=dict(mean=float(diffs[:,j].mean()),ci=np.quantile(boot[:,j],[.025,.975]).tolist(),
                      positive=int((diffs[:,j]>0).sum()))
    difference=boot[:,1]-boot[:,-1]
    result=dict(groups=len(ok),excluded_groups=len(rows)-len(ok),total=sum(r[1] for r in ok),
                kept=sum(r[2] for r in ok),removed_fraction=(sum(r[3] for r in ok)/sum(r[4] for r in ok)).tolist(),
                budget_median=np.median(np.vstack([r[5] for r in ok]),axis=0).tolist(),table=table,
                matched_minus_strict=[float((diffs[:,1]-diffs[:,-1]).mean()),*np.quantile(difference,[.025,.975]).tolist()])
    print(result)
    write('mask.json',dict(report=result,protocol=sha(PROTOCOL),source=sha('results/r5/new_predictions.json'),
                           script=sha('src/r5_mask.py'),seconds=time.perf_counter()-start))


if __name__=='__main__':run()
