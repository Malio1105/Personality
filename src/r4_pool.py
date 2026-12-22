"""Paired capacity controls. Frozen encoder features, fixed ridge, training buckets only."""
from r3_common import *
from r3_encode import validation,vectors
from r3_predict import paired_other
from r2_features import features
POOL=('NONE','MEAN','LME2','LME8','LME32','MAX','PAIR','CTX')
COND=('copy','prefix','foreign')
def stack_features(x,cc,extra=None,qextra=None):
    """Output [perturbation, original item, channel]; first row is unmodified.
    For extra dimensions r_ij = cosine of original item i and extra option j."""
    n=len(x)
    others=cc[~np.eye(n,dtype=bool)].reshape(n,n-1)
    if extra is None:extra=np.empty((n,0));qextra=np.array([])
    tot=1+extra.shape[1]
    result=np.empty((tot,n,15),float)
    result[:,:,:9]=x[:,:9]
    result[0,:,9]=others.mean(1)
    result[0,:,10]=others.max(1)
    result[1:,:,9]=(others.sum(1)+extra.T)/n
    result[1:,:,10]=np.maximum(others.max(1),extra.T)
    for k,beta in enumerate((2,8,32),11):
        sums=np.exp(beta*others).sum(1)
        result[0,:,k]=np.log(sums/(n-1))/beta
        result[1:,:,k]=np.log((sums+np.exp(beta*extra.T))/n)/beta
    result[0,:,14]=x[:,0]*x[:,0].mean()
    result[1:,:,14]=x[:,0]*(x[:,0].sum()+qextra[:,None])/(n+1)
    np.testing.assert_allclose(result[0,:,9:11],x[:,4:6],atol=1e-10,rtol=0)
    assert np.isfinite(result).all()
    return result
def columns(k,hist):
    ix={'MEAN':[9],'MAX':[10],'NONE':[],'PAIR':[9,10],'LME2':[11],'LME8':[12],'LME32':[13],'CTX':[14]}
    return [0,1,2,3]+ix[k]+([6,7,8] if hist else [])
def training():
    old=load('results/r2/features.json')
    cache=load(OUT+'training_geometry.json')
    assert cache['meta']['source']==sha('results/r2/features.json')
    assert all(sha('data/'+b+'.json')==old['meta']['data'][b] for b in BUCKETS)
    y={i:r['answer'][0]-1 for b in BUCKETS for i,r in load('data/'+b+'.json').items()}
    mat=[stack_features(np.asarray(old['rows'][i]['x']),np.asarray(cache['rows'][i]))[0] for i in y]
    return {k+str(h):fit(mat,list(y.values()),columns(k,h)) for k in POOL for h in (0,1)}

def score(z,m):
    return z[:,:,m['columns']]@(np.asarray(m['weight'])/np.asarray(m['scale']))
def order(scores,tie):
    # Stable lexicographic tie breaker, identical to r2_train.predict.
    ix=np.argsort(np.asarray(tie),kind='stable')
    return ix[np.argsort(-np.round(scores[:,ix],10),axis=1,kind='stable')]+1
def validation_inputs(d,v,p,lex,i,clean):
    _,q,h,c=d[i]
    x,_=features(q,h,c,['unused']*len(h),v,lex)
    cc=sim(v,c,c)
    tie=[digest(norm(t).encode()) for t in c]
    if not clean:return stack_features(x,cc),tie
    other=paired_other(i,d)[2]
    allv=np.vstack([v[t] for t in c]+[p['Product: '+t] for t in c]+[v[other]])
    extra=allv[:len(c)]@allv.T
    qs=allv@v[q]
    return stack_features(x,cc,extra,qs),tie

def main():
    start=time.perf_counter();models=training()
    train_time=time.perf_counter()-start
    d=validation();v,p=vectors(d);lex=encode(v.keys(),'bow')
    old=load(OUT+'predictions.json')['rows']
    rows={};max_delta=0.
    for i,(_,q,h,c) in d.items():
        n=len(c);clean='prefix' in old[i]
        z,tie=validation_inputs(d,v,p,lex,i,clean)
        rows[i]={}
        for name,m in models.items():
            raw=score(z,m);orderlist=order(raw,tie)
            first=orderlist[:,0].tolist()
            margin=np.sort(raw[0])
            rows[i][name]=dict(order=orderlist[0].tolist(),margin=float(margin[-1]-margin[-2]))
            if clean:
                rows[i][name].update(copy=first[1:n+1],prefix=first[n+1:2*n+1],foreign=first[-1:])
                if name.startswith('NONE'):assert len(set(first))==1
            if name in ('PAIR0','PAIR1','NONE0'):
                mkey={'PAIR0':'SET','PAIR1':'HIST','NONE0':'Q'}[name]
                assert old[i]['base'][mkey]==orderlist[0].tolist()
                if clean:
                    for case in COND:
                        assert [o[0] for o in old[i][case][mkey]]==rows[i][name][case]
    meta=dict(seconds=time.perf_counter()-start,training_seconds=train_time,script=sha('src/r4_pool.py'),
              partition=sha(OUT+'partition.json'),geometry=sha(OUT+'training_geometry.json'),
              protocol=sha('reports/19-跨聚合器对照协议.md'))
    archive('pool_predictions.json',dict(meta=meta,models=models,rows=rows));print(meta)
if __name__=='__main__':main()
