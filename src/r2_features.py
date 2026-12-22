"""Compute candidate features on the three local development buckets without labels."""
from pilot import ROOT,load,save,records,encode,sim,tokens,norm,digest,chain,np,time,BUCKETS
from blind import actions
from pathlib import Path
COLUMNS=['q_dense','q_lex','q_cover','log_words','set_avg','set_max',
         'b2_avg','b2_max','b2_lex','a1_avg','a1_max','a1_lex','commit_avg','commit_lex']
def features(q,h,c,act,vec,lex):
    assert len(act)==len(h)
    base=sim(vec,[q],c)[0]
    bow=sim(lex,[q],c)[0]
    query=set(tokens(q))
    cover=[len(query&set(tokens(t)))/max(1,len(query)) for t in c]
    lens=np.log1p([len(tokens(t)) for t in c])
    cc=sim(vec,c,c)
    np.fill_diagonal(cc,0)
    avg=cc.sum(1)/(len(c)-1)
    np.fill_diagonal(cc,-np.inf)
    cols=[base,bow,cover,lens,avg,cc.max(1)]
    hc=sim(vec,h,c)
    qh=sim(vec,h,[q])[:,0]
    hist={}
    for method,s in [('B2',qh),('A1',qh+np.ptp(hc,axis=1))]:
        ix=np.argsort(-np.round(s,10),kind='stable')[:3]
        hist[method]=(ix+1).tolist()
        term=sim(lex,[h[j] for j in ix],c)
        cols.extend([hc[ix].mean(0),hc[ix].max(0),term.max(0)])
        if method=='B2':
            mask=np.array([act[j] in ('order product','add product to cart') for j in ix],float)
            extra=[mask@hc[ix]/3,mask@term/3]
    x=np.stack(cols+extra,axis=1)
    assert np.isfinite(x).all()
    return x,hist

def main():
    start=time.perf_counter()
    d=records();a=actions()
    old=load('results/dense/predictions.json')
    data={b:digest((ROOT/'data'/(b+'.json')).read_bytes()) for b in BUCKETS}
    assert data==old['meta']['data']
    vocab=list(chain.from_iterable([q]+h+c for b,q,h,c in d.values()))
    v=encode(vocab,'dense');lex=encode(vocab,'bow')
    rows={}
    for i,(b,q,h,c) in d.items():
        x,hist=features(q,h,c,a[i],v,lex)
        for k,r in hist.items():
            assert old['rows'][i]['preds'][k+'_3']['history']==r
        xr,_=features(q,h,c[::-1],a[i],v,lex)
        assert np.allclose(x,xr[::-1],rtol=0,atol=1e-10)
        rows[i]=dict(bucket=b,qid=digest(norm(q).encode()),hid=digest('\n'.join(map(norm,h)).encode()),
                     dup=len(set(map(norm,c)))!=len(c),x=x.tolist(),hist=hist,
                     tie=[digest(norm(t).encode()) for t in c])
    meta=dict(seconds=time.perf_counter()-start,data=data,script=digest(Path(__file__).read_bytes()),
              encoder=digest((ROOT/'models/model.onnx').read_bytes()),columns=COLUMNS)
    save('results/r2/features.json',dict(meta=meta,rows=rows))
    print(len(rows),meta)
if __name__=='__main__':main()
