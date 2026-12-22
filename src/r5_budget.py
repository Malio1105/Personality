"""Compare lexical masking against random thinning at exactly the same per-item budget."""
from r5_mask import expected,load,write,sha,read_new,gold_map,tokens,norm,np,contrast
from r5_cross_score import study
PROTOCOL='reports/32-排除重名与等预算对照.md'


def matched(g,d,v,y):
    ids=g['ids']
    out=[]
    for i in ids:
        q=set(tokens(d[i][1]))
        c=d[i][3]
        h=[d[k][2] for k in ids]
        hv=[np.stack([v[i][t] for t in a]) for a in h]
        inv=[[(norm(t),set(tokens(t))-q) for t in a] for a in h]
        row=[]
        for j,t in enumerate(c):
            if j==y[i]:continue
            a=set(tokens(t))-q
            key=norm(t)
            full=[vec@v[i][t] for vec in hv]
            strict=[x[[name!=key and a.isdisjoint(s) for name,s in words]]
                    for x,words in zip(full,inv)]
            k=min(map(len,strict))
            assert k>0
            row.append([[expected(x,k),expected(z,k)] for x,z in zip(full,strict)])
        out.append(np.mean(row,axis=0))
    return contrast(np.stack(out),np.arange(len(ids)))


def main():
    d,p,v=read_new()
    y,_=gold_map(p)
    groups=load('results/r5/new_predictions.json')['blocks']
    x=np.stack([matched(g,d,v,y) for g in groups])
    old=load('results/r5/mask.json')['report']
    assert len(x)==old['groups'] and old['excluded_groups']==0
    np.testing.assert_allclose(x[:,1].mean(),old['table']['no_shared_word']['mean'],atol=1e-10,rtol=0)
    x=np.column_stack([x,x[:,0]-x[:,1]])
    rng=np.random.default_rng(20261224)
    boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    result={name:[float(x[:,j].mean()),*np.quantile(boot[:,j],[.025,.975]).tolist()]
            for j,name in enumerate(['random','strict','difference'])}
    print(result)
    write('budget.json',dict(report=result,protocol=sha(PROTOCOL),script=sha('src/r5_budget.py'),
                             source=sha('results/r5/mask.json')))


if __name__=='__main__':main()
