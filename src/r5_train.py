"""Local grouped cross-fitting and frozen history-aware and history-free logit baselines."""
from r5_audit import observed,lookup,write,np,norm,encode,sha,digest,time
from r5_cross_score import labels
from r3_split import component_map
from r3_common import fit, sim
from r2_features import features
from r4_signal import lexical_best
from r3_score import cluster_ci
PROTO='reports/28-交叉配对结果与本机训练协议.md'
COLS={'Q':4,'BASE':6,'FULL':11}


def matrix(q,h,c,v,lex):
    base=features(q,h,c,['unused']*len(h),v,lex)[0][:,:6]
    hc=sim(v,h,c)
    largest=hc.max(1,keepdims=True)
    second=np.partition(hc,-2,axis=1)[:,-2,None]
    gap=hc-np.where(hc==largest,second,largest)
    return np.column_stack([base,hc.max(0),hc.mean(0),lexical_best(h,c,lex),
                            gap.max(0),(gap>1e-10).mean(0)])


def design(d,vec):
    lex=encode((t for _,q,h,c in d.values() for t in [q]+h+c),'bow')
    return {i:matrix(q,h,c,vec[i],lex) for i,(_,q,h,c) in d.items()}


def train(ids,x,y):
    return {m:fit([x[i] for i in ids],[y[i] for i in ids],list(range(k))) for m,k in COLS.items()}


def rank(x,c,models):
    tie=[digest(norm(t).encode()) for t in c]
    scores={m:(x[:,v['columns']]/np.asarray(v['scale']))@np.asarray(v['weight']) for m,v in models.items()}
    out={m:sorted(range(len(c)),key=lambda j:(-round(float(s[j]),10),tie[j])) for m,s in scores.items()}
    a,b=out['BASE'][0],out['FULL'][0]
    f,g=scores['FULL'],scores['BASE']
    out['GATE']=out['FULL'] if a!=b and f[b]-f[a]>g[a]-g[b] else out['BASE']
    return out


def evaluate(pred,y,group):
    ids=list(pred)
    ci=cluster_ci([group[i] for i in ids])
    metrics={}; changes={}
    good={}
    for m in ['BASE','Q','FULL','GATE']:
        ranks=np.array([pred[i][m].index(y[i])+1 for i in ids])
        good[m]=(ranks==1).astype(int)
        metrics[m]=dict(count=int(good[m].sum()),hit1=float(good[m].mean()),
                        hit3=float((ranks<=3).mean()),mrr=float((1/ranks).mean()))
        if m=='BASE':continue
        diff=good[m]-good['BASE']
        n=sum(pred[i][m][0]!=pred[i]['BASE'][0] for i in ids)
        win,loss=int((diff>0).sum()),int((diff<0).sum())
        changes[m]=dict(n=n,wins=win,losses=loss,other=n-win-loss,delta=ci(diff))
    return dict(n=len(ids),groups=len(set(group[i] for i in ids)),metrics=metrics,changes=changes,
                oracle_hits=int(np.maximum(good['BASE'],good['FULL']).sum()))


if __name__=='__main__':
    start=time.perf_counter()
    a,b=observed(); d=a|b
    x=design(d,lookup(a,b))
    group=component_map(d)[0]
    keys=sorted(set(group.values()),key=lambda g:digest(('r5:'+g).encode()))
    folds={g:k%5 for k,g in enumerate(keys)}
    y=labels(); results={}; pred={}
    for f in range(5):
        tr=[i for i in d if folds[group[i]]!=f]
        te=[i for i in d if folds[group[i]]==f]
        assert not {group[i] for i in tr}&{group[i] for i in te}
        model=train(tr,x,y)
        results[str(f)]=dict(train=tr,test=te,model=model)
        for i in te:
            pred[i]=rank(x[i],d[i][3],model)
    assert pred.keys()==d.keys()
    model=train(list(d),x,y)
    write('fit.json',dict(folds=results,model=model,group=group,predictions=pred,
                          script=sha('src/r5_train.py'),protocol=sha(PROTO),elapsed=time.perf_counter()-start))
    result=evaluate(pred,y,group)
    write('fit_scores.json',dict(report=result,source=sha('results/r5/fit.json')))
    print(result,round(time.perf_counter()-start,2))
