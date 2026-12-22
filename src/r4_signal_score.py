"""Within-list pairwise discrimination with recipient-cluster intervals."""
from r4_signal import *
from r3_score import join,cluster_ci

def measures(scores,gold):
    target=scores[...,gold-1]
    neg=np.delete(scores,gold-1,axis=-1)
    diff=np.round(target[...,None]-neg,10)
    auc=np.mean((diff>0)+.5*(diff==0),axis=-1)
    return np.stack([auc,target-neg.mean(-1),scores.mean(-1)],axis=-1)
def summarize(regime,index,data,y,part):
    stats=[];ids=[];empty=[];counts=[];empty_pair=[]
    for i,row in index.items():
        offset=row['offset']
        x=data[offset:offset+row['n']].reshape(row['shape'])
        s=slice(1,11) if regime=='near' else slice(11,None)
        w=x[s]
        if not len(w):continue
        right=measures(w[:,:10],y[i])
        left=measures(np.concatenate((np.repeat(x[0:1,:7],len(w),axis=0),w[:,10:]),axis=1),y[i])
        stats.append(np.stack((left.mean(0),right.mean(0))))
        lens=np.array(row['lengths'])
        own=np.array(lens[0,:7],float)
        lengths=np.concatenate((np.repeat(own[None,:],len(w),axis=0),lens[s,7:]),axis=1)
        empty.append((lengths==0).mean(0))
        counts.append(np.stack([lengths.mean(0),lens[s].mean(0)]))
        empty_pair.append((lens[s]==0).mean(0))
        ids.append(i)
    vals=np.stack(stats)
    boot=cluster_ci([part[i]['g'] for i in ids])
    clean=np.array([not (part[i]['dup'] or part[i]['blank']) for i in ids])
    bk=np.array([part[i]['bucket'] for i in ids])
    table={}
    for j,key in enumerate(SIGNALS):
        a,b=vals[:,0,j],vals[:,1,j]
        delta=a-b
        table[key]=dict(auc_matched=float(a[:,0].mean()),auc_wrong=float(b[:,0].mean()),
            delta_auc=boot(delta[:,0]),delta_margin=boot(delta[:,1]),delta_mean=boot(delta[:,2]),
            matched_margin=float(a[:,1].mean()),wrong_margin=float(b[:,1].mean()),
            lengths=np.mean(counts,axis=0)[:,j].tolist(),empty=float(np.mean(empty,axis=0)[j]),
            empty_wrong=float(np.mean(empty_pair,axis=0)[j]),clean=float(delta[clean,0].mean()),
            buckets={name:float(delta[bk==name,0].mean()) for name in VAL if np.any(bk==name)})
    return dict(n=len(ids),clean=int(sum(clean)),table=table)

def main():
    start=time.perf_counter()
    raw=load(OUT+'signal_index.json')
    assert raw['meta']['array']==sha(OUT+'signal.npy') and raw['meta']['script']==sha('src/r4_signal.py')
    data=np.load(ROOT/OUT/'signal.npy',allow_pickle=False)
    _,part,y=join()
    assert set(raw['rows'])==set(y)
    result={regime:summarize(regime,raw['rows'],data,y,part) for regime in ('near','same')}
    meta=dict(seconds=time.perf_counter()-start,index=sha(OUT+'signal_index.json'),script=sha('src/r4_signal_score.py'))
    archive('signal_scores.json',dict(meta=meta,report=result))
    for regime,r in result.items():
        print(regime,r['n'])
        for k,v in r['table'].items():
            print(k,np.round([v['auc_matched'],v['auc_wrong'],*v['delta_auc'],v['delta_margin'][0],v['delta_mean'][0],v['clean'],v['empty']],4),np.round(list(v['buckets'].values()),3))
if __name__=='__main__':main()
