"""Conditional permutations preserve each query group's inventory of histories."""
from r5_cross import PROTOCOL
from r5_audit import load, write, sha, np
from r3_common import VAL, BUCKETS
from itertools import combinations
SEED = 20261223
B = 19999


def labels():
    return {i:r['answer'][0]-1 for b in [*BUCKETS,*VAL]
            for i,r in load('data/'+('r3/' if b in VAL else '')+b+'.json').items()}


def study(block, gold, mode, clean):
    take = [k for k,r in enumerate(block['rows']) if not clean or r['clean']]
    if len(take)<2:
        return None
    outputs = []
    for k in take:
        s = np.asarray(block['rows'][k]['scores'][mode])[take]
        y = gold[block['ids'][k]]
        target = s[:,y]
        rest = np.delete(s,y,axis=1)
        diff = (target[:,None]-rest).round(10)
        auc = ((diff>0) + .5*(diff==0)).mean(1)
        outputs.append(np.stack([s.mean(1),rest.mean(1),target-rest.mean(1),auc],axis=1))
    return np.stack(outputs)


def contrast(m,perm):
    n = len(m)
    ix = np.arange(n)
    chosen = m[ix,perm].mean(-2)
    return (n*chosen-m.sum(1).mean(0))/(n-1)


def summarize(mats):
    rng = np.random.default_rng(SEED)
    values = np.stack([contrast(m,np.arange(len(m))) for m in mats])
    obs = values.mean(0)
    null = np.zeros((B,4))
    pair = []
    for m in mats:
        p = rng.random((B,len(m))).argsort(axis=1)
        null += contrast(m,p)/len(mats)
        for i,j in combinations(range(len(m)),2):
            pair.append((m[i,i]+m[j,j]-m[i,j]-m[j,i])/2)
    pair = np.array(pair).round(10)
    boot = values[rng.integers(len(mats),size=(10000,len(mats)))].mean(1)
    bounds = np.quantile(boot,[.025,.975],axis=0)
    pv = (1+(np.abs(null)>=np.abs(obs)-1e-12).sum(0))/(B+1)
    out = dict(groups=len(mats),n=sum(map(len,mats)),pairs=len(pair),stats={})
    for j,k in enumerate(['pool','non_target','margin','win']):
        out['stats'][k] = dict(delta=[float(obs[j]),*bounds[:,j].tolist()],p=float(pv[j]),
            wins=int((pair[:,j]>0).sum()),losses=int((pair[:,j]<0).sum()),ties=int((pair[:,j]==0).sum()))
    return out


if __name__ == '__main__':
    raw = load('results/r5/cross.json')
    assert raw['meta']['protocol'] == sha(PROTOCOL) and raw['meta']['script']==sha('src/r5_cross.py')
    gold = labels()
    result = {}
    for mode in ('full','top3','lexical'):
        for clean in [False, True]:
            name = mode+('_clean' if clean else '')
            mats = [study(g,gold,mode,clean) for g in raw['groups']]
            result[name] = summarize([m for m in mats if m is not None])
            print(name, [(k,np.round(v['delta'],5).tolist(),v['p']) for k,v in result[name]['stats'].items()])
    write('cross_scores.json',dict(seed=SEED,draws=B,source=sha('results/r5/cross.json'),
          script=sha('src/r5_cross_score.py'),report=result))
