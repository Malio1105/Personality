"""Separate gold join and cluster-paired inference; no retraining."""
from r3_common import *
def cluster_ci(group):
    _,codes=np.unique(group,return_inverse=True)
    size=np.bincount(codes)
    ix=np.random.default_rng(20261222).integers(0,len(size),(10000,len(size)),dtype=np.int32)
    den=size[ix].sum(1)
    def report(x):
        z=np.bincount(codes,weights=x)[ix].sum(1)/den
        lo,hi=np.quantile(z,[.025,.975])
        return [float(np.mean(x)),float(lo),float(hi)]
    return report

def join():
    p=load(OUT+'predictions.json')
    part=load(OUT+'partition.json')
    assert part['meta']['data']==data_files()
    assert p['meta']['split']==sha(OUT+'partition.json')
    assert p['meta']['models']==sha(OUT+'models.json')
    assert p['meta']['script']==sha('src/r3_predict.py')
    rows=p['rows']
    assert set(rows)=={i for i,r in part['rows'].items() if not r['exclude']}
    y={}
    for b in VAL:
        for i,r in load('data/r3/'+b+'.json').items():
            if i in rows:
                a,=r['answer']
                assert 1<=a<=part['rows'][i]['n']
                y[i]=a
    assert y.keys()==rows.keys()
    return rows,part['rows'],y

def summarize(rows,part,y,ids):
    report=cluster_ci([part[i]['g'] for i in ids])
    buckets=np.array([part[i]['bucket'] for i in ids])
    res=dict(n=len(ids),clusters=len(set(part[i]['g'] for i in ids)),models={},contrasts={})
    hits={}
    for m in NAMES:
        rr=np.array([rows[i]['base'][m].index(y[i])+1 for i in ids])
        hits[m]=(rr==1).astype(int)
        res['models'][m]=dict(count=int(sum(rr==1)),hit1=float((rr==1).mean()),
                              hit3=float((rr<=3).mean()),mrr=float((1/rr).mean()),
                              tied=sum(rows[i]['tied'][m] for i in ids))
    for a,b in [('HIST','SET'),('UHIST','USET'),('SET','Q'),('USET','SET'),('UHIST','HIST')]:
        diff=hits[a]-hits[b]
        res['contrasts'][a+'-'+b]=dict(ci=report(diff),wins=int(sum(diff==1)),losses=int(sum(diff==-1)),
                buckets={k:float(diff[buckets==k].mean()) for k in VAL})
    return res

def stress(rows,part,y,ids,condition):
    report=cluster_ci([part[i]['g'] for i in ids])
    buckets=np.array([part[i]['bucket'] for i in ids])
    res=dict(models={},contrasts={}); trials={}
    for m in NAMES:
        ranks=[np.array([o.index(y[i])+1 for o in rows[i][condition][m]]) for i in ids]
        trials[m]=[(r==1).astype(int) for r in ranks]
        flip=np.array([np.mean([o[0]!=rows[i]['base'][m][0] for o in rows[i][condition][m]]) for i in ids])
        res['models'][m]=dict(flip=report(flip),hit1=float(np.mean([np.mean(r==1) for r in ranks])),
              hit3=float(np.mean([np.mean(r<=3) for r in ranks])),mrr=float(np.mean([np.mean(1/r) for r in ranks])))
    for a,b in [('HIST','SET'),('UHIST','USET')]:
        orig=np.array([int(rows[i]['base'][a][0]==y[i])-int(rows[i]['base'][b][0]==y[i]) for i in ids])
        diffs=[xa-xb-g for xa,xb,g in zip(trials[a],trials[b],orig)]
        means=np.array([d.mean() for d in diffs])
        rate=lambda fn:float(np.mean([fn(d).mean() for d in diffs]))
        cm=report(means)
        per={k:float(means[buckets==k].mean()) for k in VAL}
        replicated=sum(x*cm[0]>0 for x in per.values())
        decision='uncertain'
        if cm[1]*cm[2]>0 and abs(cm[0])>=.01 and replicated>=3:decision='retest'
        elif cm[1]>-.01 and cm[2]<.01:decision='small'
        res['contrasts'][a+'-'+b]=dict(delta=cm,before=float(orig.mean()),after=float(orig.mean()+means.mean()),
              changed=rate(lambda d:d!=0),positive=rate(lambda d:d>0),negative=rate(lambda d:d<0),
              two_step=rate(lambda d:abs(d)==2),by_bucket=per,decision=decision)
    return res
def main():
    rows,part,y=join()
    ids=[i for i in rows if not(part[i]['blank'] or part[i]['dup'])]
    assert all(('copy' in rows[i])==(i in ids) for i in rows)
    similarity=[s for i in ids for s in rows[i]['similarity']]
    results={'all':summarize(rows,part,y,list(rows)),'clean':summarize(rows,part,y,ids)}
    for condition in ['copy','prefix','foreign']:
        results[condition]=stress(rows,part,y,ids,condition)
    results['meta']=dict(predictions=sha(OUT+'predictions.json'),script=sha('src/r3_score.py'),
        seed=20261222,quantity_pairs=sum(len(r['quantity_pairs']) for r in rows.values()),
        quantity_lists=sum(bool(r['quantity_pairs']) for r in rows.values()),n_perturbed=len(similarity),
        prefix_cosine_quantiles=np.quantile(similarity,[0,.05,.5,.95,1]).tolist())
    archive('scores.json',results)
    print(results['meta']);print(results['all'])
    print('clean',results['clean']['contrasts']['HIST-SET'])
    for c in ('copy','prefix','foreign'):
        print(c,results[c]['contrasts'],{m:round(v['flip'][0],5) for m,v in results[c]['models'].items()})
if __name__=='__main__':main()
