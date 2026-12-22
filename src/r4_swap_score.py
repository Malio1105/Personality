from r3_common import *
from r3_score import join,cluster_ci

def evaluate(regime,raw,pred,part,y):
    ids=[i for i,r in raw.items() if r['regimes'][regime]]
    if not ids:return dict(n=0)
    ci=cluster_ci([part[i]['g'] for i in ids])
    counts=Counter();data=[];switches=[]
    for i in ids:
        r=raw[i]; positions=r['regimes'][regime]
        counts.update(r['donors'][k] for k in positions)
        ords=[r['orders'][j] for j in positions]
        base=r['orders'][0]
        rs=[np.array([o.index(y[i])+1 for o in group]) for group in
            ([base],[pred[i]['base']['SET']],[r['off']],ords)]
        data.append([[np.mean(rank==1),np.mean(1/rank)] for rank in rs])
        switches.append(np.mean([o[0]!=base[0] for o in ords]))
    x=np.array(data);keys=['matched','SET','OFF','mismatch']
    return dict(n=len(ids),clusters=len({part[i]['g'] for i in ids}),
        pairs=sum(counts.values()),donors=len(counts),max_reuse=max(counts.values()),
        avg_top_disagreement=float(np.mean(switches)),
        stats={k:dict(hit1=float(x[:,j,0].mean()),mrr=float(x[:,j,1].mean())) for j,k in enumerate(keys)},
        matched_minus={k:dict(hit1=ci(x[:,0,0]-x[:,j,0]),mrr=ci(x[:,0,1]-x[:,j,1])) for j,k in enumerate(keys) if j})

def main():
    raw=load(OUT+'swap_predictions.json')
    assert raw['meta']['source']==sha(OUT+'predictions.json') and raw['meta']['script']==sha('src/r4_swap.py')
    pred,part,y=join();rows=raw['rows']
    assert rows.keys()==pred.keys()
    report={k:evaluate(k,rows,pred,part,y) for k in ('bucket','near','same')}
    archive('swap_scores.json',dict(report=report,source=sha(OUT+'swap_predictions.json'),script=sha('src/r4_swap_score.py')))
    for name,r in report.items():print(name,r)
if __name__=='__main__':main()
