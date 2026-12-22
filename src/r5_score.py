"""Frozen replication analysis. No fitting or adjustment on replication outcomes."""
from r5_audit import load,sha,np,write
from r5_prepare import NEW, REG, trusted
from r5_cross_score import study,summarize,contrast
from r5_train import evaluate
from collections import defaultdict


def gold_map(p):
    gold={}
    bucket={}
    for b in NEW:
        for i,r in load('data/r5/'+b+'.json').items():
            if i in p['group']:
                y,=r['answer']
                gold[i]=y-1
                bucket[i]=b
    return gold,bucket


def describe(mats):
    if not mats:return dict(groups=0)
    by_group=np.stack([contrast(m,np.arange(len(m))) for m in mats])
    weights=[len(m)*(len(m)-1)//2 for m in mats]
    avg=by_group.mean(0)
    weighted=np.average(by_group,weights=weights,axis=0)
    result=dict(groups=len(mats),pairs=sum(weights),stats={})
    if len(mats)>1:
        loo=(by_group.sum(0)-by_group)/(len(mats)-1)
    for k,name in enumerate(['pool','non_target','margin','win']):
        s=dict(equal_group=float(avg[k]),equal_pair=float(weighted[k]),
               positives=int((by_group[:,k]>0).sum()))
        if len(mats)>1:s['drop_one']=[float(loo[:,k].min()),float(loo[:,k].max())]
        result['stats'][name]=s
    return result


def score():
    p=load('results/r5/new_partition.json')
    raw=load('results/r5/new_predictions.json')
    meta=raw['meta']
    assert meta['protocol']==sha(REG)==p['protocol']
    assert meta['script']==sha('src/r5_predict.py') and meta['fit']==sha('results/r5/fit.json')
    assert meta['partition']==sha('results/r5/new_partition.json') and p['files']==trusted()
    assert meta['cache']==sha('results/r5/new_cache.json')
    y,bucket=gold_map(p)
    assert raw['pred'].keys()==y.keys()==p['group'].keys()
    assert all(y[i] in row['BASE'] for i,row in raw['pred'].items())
    assert sorted([i for g in raw['blocks'] for i in g['ids']])==sorted(p['paired'])
    out={}
    for mode in ['full','lexical','top3']:
        for clean in [False,True]:
            mats=[study(g,y,mode,clean) for g in raw['blocks']]
            mats=[m for m in mats if m is not None]
            out[mode+('_clean' if clean else '')]=summarize(mats)
            if mode=='full' and not clean:
                out['sensitivity']=describe(mats)
                within=defaultdict(list)
                for g,m in zip(raw['blocks'],mats):
                    for b in NEW:
                        take=[k for k,i in enumerate(g['ids']) if bucket[i]==b]
                        if len(take)>1:within[b].append(m[take][:,take])
                out['within']={b:describe(within[b]) for b in NEW}
    main=out['full']
    out['replication']={name:bool(main['groups']>=50 and main['stats'][name]['p']<=.025
                                  and sign*main['stats'][name]['delta'][0]>0)
                        for name,sign in [('pool',1),('margin',-1)]}
    out['ranking']=evaluate(raw['pred'],y,p['group'])
    return dict(report=out,script=sha('src/r5_score.py'),protocol=sha(REG),
                source=sha('results/r5/new_predictions.json'))


if __name__=='__main__':
    s=score()
    write('new_scores.json',s)
    for name in ['full','full_clean','lexical','top3','sensitivity','within','replication','ranking']:
        print(name,s['report'][name])
