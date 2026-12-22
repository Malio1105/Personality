"""Post-hoc accounting on saved validation inputs. No parameter estimation."""
from r3_common import *
from r3_encode import validation,vectors
from r3_score import join,cluster_ci
from r2_features import features

def four(x,models):
    s,h=models['SET'],models['HIST']
    u=np.array(s['weight'])/np.array(s['scale'])
    v=np.array(h['weight'])/np.array(h['scale'])
    a=x[:,:6]@u;b=x[:,:6]@v[:6];t=x[:,6:9]@v[6:]
    return np.column_stack((a,b,a+t,b+t))
def heads(z,tie):
    return np.array([min(range(len(z)),key=lambda i:(-round(float(col[i]),10),tie[i]))+1 for col in z.T])
def contributions(hit):
    s,h,st,ht=hit
    return np.array([ht-s, ((st-s)+(ht-h))/2, ((h-s)+(ht-st))/2])
def main():
    start=time.perf_counter()
    pred,part,y=join();d=validation();v,p=vectors(d)
    lex=encode(v.keys(),'bow')
    models=load(OUT+'models.json')['models']
    ids=[i for i in d if 'prefix' in pred[i]]
    ci=cluster_ci([part[i]['g'] for i in ids])
    allstats={}
    for i in ids:
        b,q,h,c=d[i];n=len(c);tie=[digest(norm(t).encode()) for t in c]
        x,_=features(q,h,c,['unused']*len(h),v,lex)
        base=heads(four(x,models),tie)
        assert base[0]==pred[i]['base']['SET'][0] and base[3]==pred[i]['base']['HIST'][0]
        hits=(base==y[i]).astype(float);g=hits[3]-hits[0]
        record=dict(base=hits.tolist())
        for cond in ('copy','prefix'):
            cc=sim(v,c,c) if cond=='copy' else np.vstack([v[t] for t in c])@np.vstack([p['Product: '+t] for t in c]).T
            tally=Counter()
            for j in range(n):
                avg=x[:,4]+(cc[:,j]-x[:,4])/n
                mx=np.maximum(x[:,5],cc[:,j])
                for name in ('avg','max','both'):
                    z=x.copy()
                    if name!='max':z[:,4]=avg
                    if name!='avg':z[:,5]=mx
                    top=heads(four(z,models),tie)
                    for k,m in [(0,'SET'),(3,'HIST')]:
                        tally[name+'_'+m+'_flip']+=int(top[k]!=base[k])
                        tally[name+'_'+m+'_tocopy']+=int(top[k]!=base[k] and top[k]==j+1)
                assert top[0]==pred[i][cond]['SET'][j][0] and top[3]==pred[i][cond]['HIST'][j][0]
                mechanism=('neither','set_only','hist_only','both_switch')[int(top[0]!=base[0])+2*int(top[3]!=base[3])]
                hs=(top==y[i]).astype(float)
                for k,s in enumerate(('s','h','st','ht')):tally[s]+=hs[k]
                delta=hs[3]-hs[0]-g
                tally[mechanism+'_prob']+=1
                tally[mechanism+'_change']+=int(delta!=0)
                tally[mechanism+'_delta']+=delta
                tally['same_winner_after']+=int(top[0]==top[3])
                tally['both_switch_to_copy']+=int(mechanism=='both_switch' and top[0]==top[3]==j+1)
            record[cond]={k:float(value/n) for k,value in tally.items()}
        allstats[i]=record
    def summary(mat):
        effects=np.array([contributions(row) for row in mat])
        np.testing.assert_allclose(effects[:,0],effects[:,1]+effects[:,2],atol=1e-12)
        return {k:ci(v) for k,v in zip(('total','history','refit'),effects.T)}
    orig=np.array([r['base'] for r in allstats.values()])
    out=dict(base=summary(orig),base_hit=orig.mean(0).tolist())
    primary=load(OUT+'scores.json')
    for cond in ('copy','prefix'):
        stats=[r[cond] for r in allstats.values()]
        mat=np.array([[r[k] for k in ('s','h','st','ht')] for r in stats])
        avg={k:float(np.mean([r.get(k,0) for r in stats])) for k in sorted(set().union(*stats))}
        out[cond]=dict(shift=summary(mat-orig),raw=summary(mat),hit=mat.mean(0).tolist(),switch=avg)
        for key in ('prob','change','delta'):
            observed=sum(avg[k] for k in avg if k.endswith('_'+key))
            target=primary[cond]['contrasts']['HIST-SET']
            expected={'prob':1,'change':target['changed'],'delta':target['delta'][0]}[key]
            assert abs(observed-expected)<1e-10
    meta=dict(seconds=time.perf_counter()-start,source=sha(OUT+'predictions.json'),script=sha('src/r3_decompose.py'))
    archive('decomposition.json',dict(meta=meta,results=out,rows=allstats))
    print(meta);print(out['base']);print(out['prefix'])
if __name__=='__main__':main()
