"""Evaluate saved predictions. No encoder or retrieval calls."""
from pilot import load,save,BUCKETS,SEED,digest,ROOT
from collections import Counter
import numpy as np
import sys
def ci(groups):
    _,ix=np.unique(groups,return_inverse=True)
    sizes=np.bincount(ix)
    draws=np.random.default_rng(SEED).integers(0,len(sizes),(10000,len(sizes)))
    den=sizes[draws].sum(1)
    def paired(x,y):
        d=x.astype(float)-y.astype(float)
        num=np.bincount(ix,weights=d)
        low,high=np.quantile(num[draws].sum(1)/den,[.025,.975])
        return dict(n=len(x),delta=float(d.mean()),low=float(low),high=float(high),
                    wins=int(sum(d>0)),losses=int(sum(d<0)))
    return paired
def score(mode):
    path='results/'+mode+'/'
    raw=load(path+'predictions.json')
    rows=raw['rows']
    gold={}
    for b in BUCKETS:
        assert digest((ROOT/'data'/(b+'.json')).read_bytes())==raw['meta']['data'][b]
        for i,r in load('data/'+b+'.json').items():
            answer,=r['answer']
            assert 1<=answer<=rows[i]['diag']['n']
            gold[i]=answer
    assert set(rows)==set(gold)
    ids=list(rows)
    def field(name):
        return np.array([rows[i]['diag'][name] for i in ids])
    groups=field('group')
    paired=ci(groups)
    names=list(rows[ids[0]]['preds'])
    ranks={}
    for key in names:
        ranks[key]=np.array([rows[i]['preds'][key]['order'].index(gold[i])+1 for i in ids])
    hits={k:v==1 for k,v in ranks.items()}
    metrics={k:dict(hit1=float((r==1).mean()),count=int((r==1).sum()),hit3=float((r<=3).mean()),
                    mrr=float((1/r).mean())) for k,r in ranks.items()}
    main='A1_3'
    comparisons={k:paired(hits[main],hits[k]) for k in names if k.endswith('_3') or k in ('B0','ALL')}
    budgets={k:paired(hits['A1_'+k],hits['MAX_'+k]) for k in ('1','3','5')}
    masks={'clean':~(field('dup')|field('overlap')),'short':field('length')<60,'full':field('length')==60}
    for b in BUCKETS:masks[b]=np.array([rows[i]['bucket']==b for i in ids])
    for key in ['sim','gap','n']:
        z=field(key);med=np.median(z)
        masks[f'{key}<={med:.5f}']=z<=med
        masks[f'{key}>{med:.5f}']=z>med
    slices={k:dict(n=int(m.sum()),**{a:float(hits[a][m].mean()) for a in comparisons}) for k,m in masks.items() if m.any()}
    flips={key:{kind:[i for j,i in enumerate(ids) if v[j]] for kind,v in
            [('win',hits[main]&~hits[key]),('loss',~hits[main]&hits[key])]} for key in comparisons}
    diag=dict(n=len(ids),query_groups=len(set(groups)),history_groups=len(set(field('history_hash'))),
              dup=int(sum(field('dup'))),overlap=int(sum(field('overlap'))),same_set=int(sum(field('same_set'))),
              same_top=int(sum(rows[i]['preds'][main]['order'][0]==rows[i]['preds']['MAX_3']['order'][0] for i in ids)),
              candidate_range=[int(min(field('n'))),int(max(field('n')))],mean_candidates=float(field('n').mean()),
              uniform_expected=float((1/field('n')).mean()),first=int(sum(y==1 for y in gold.values())),
              positions=dict(Counter(gold.values())))
    report=dict(metrics=metrics,paired=comparisons,budgets=budgets,slices=slices,flips=flips,audit=diag,
                prediction_hash=digest((ROOT/path/'predictions.json').read_bytes()))
    save(path+'evaluation.json',report)
    print(mode,diag)
    for k in comparisons:print(k,metrics[k]['count'],round(metrics[k]['mrr'],4),comparisons[k])
    print('budgets',budgets)
if __name__=='__main__':
    for mode in sys.argv[1:]:score(mode)
