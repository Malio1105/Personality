"""Read-only scoring of frozen aggregator diagnoses and fixed-margin sensitivity."""
from r4_pool import *
from r3_score import join,cluster_ci

def measures(models,rows,y,ids,part):
    boot=cluster_ci([part[i]['g'] for i in ids])
    table={}
    for pool in POOL:
        stats={};base={};perturb={}
        for h in (0,1):
            k=pool+str(h);m=models[k]
            rr=[r[k]['order'].index(y[i])+1 for i,r in rows.items()]
            hits=np.array([rows[i][k]['order'][0]==y[i] for i in ids],int)
            base[h]=hits
            stat=dict(hit1=rr.count(1),mrr=float(np.mean(1/np.array(rr))),margin=float(np.median([rows[i][k]['margin'] for i in ids])))
            slope=np.array(m['weight'])/np.asarray(m['scale'])
            stat['pool_slopes']=[float(w) for j,w in zip(m['columns'],slope) if j>=9]
            stat['pool_weights']=[w for j,w in zip(m['columns'],m['weight']) if j>=9]
            for cond in COND:
                top=[np.array(rows[i][k][cond]) for i in ids]
                rate=np.array([(t!=rows[i][k]['order'][0]).mean() for t,i in zip(top,ids)])
                correct=np.array([(t==y[i]).mean() for t,i in zip(top,ids)])
                perturb[h,cond]=correct-hits
                stat[cond]=dict(flip=float(rate.mean()),hit1=float(correct.mean()))
            stats[str(h)]=stat
        stats['clean_gain']=boot(base[1]-base[0])
        for cond in COND:stats['shift_'+cond]=boot(perturb[1,cond]-perturb[0,cond])
        table[pool]=stats
    return table

def fixed_margins(d,v,p,lex,ids,models):
    names=('MEAN','LME2','LME8','LME32','MAX')
    stats={k+str(h):[] for k in names for h in (0,1)}
    for i in ids:
        z,tie=validation_inputs(d,v,p,lex,i,True)
        n=len(tie)
        for h in (0,1):
            ref=models['PAIR'+str(h)]
            original=score(z[:1],ref)[0]
            slope=ref['weight'][5]/ref['scale'][5]
            first=order(original[None,:],tie)[0,0]
            margin=np.sort(original)[-1]-np.sort(original)[-2]
            for k in names:
                col=columns(k,0)[-1]
                delta=(z[n+1:2*n+1,:,col]-z[0,:,col])*slope
                changed=order(original+delta,tie)[:,0]!=first
                diameter=np.ptp(delta,axis=1)
                safe=diameter<margin-1e-9
                assert not np.any(safe&changed)
                stats[k+str(h)].append([changed.mean(),safe.mean(),diameter.mean()])
    return {k:dict(zip(('flip','certified_stable','mean_diameter'),np.mean(values,axis=0).tolist())) for k,values in stats.items()}

def main():
    start=time.perf_counter()
    a=load(OUT+'pool_predictions.json')
    assert a['meta']['script']==sha('src/r4_pool.py')
    _,part,y=join()
    rows=a['rows'];models=a['models']
    ids=[i for i in rows if 'prefix' in rows[i]['PAIR0']]
    table=measures(models,rows,y,ids,part)
    primary=load(OUT+'scores.json')
    np.testing.assert_allclose(table['PAIR']['shift_prefix'],primary['prefix']['contrasts']['HIST-SET']['delta'],atol=1e-12)
    d=validation();v,p=vectors(d);lex=encode(v.keys(),'bow')
    fixed=fixed_margins(d,v,p,lex,ids,models)
    meta=dict(seconds=time.perf_counter()-start,source=sha(OUT+'pool_predictions.json'),script=sha('src/r4_score.py'))
    archive('pool_scores.json',dict(meta=meta,table=table,fixed=fixed))
    for k,t in table.items():
        print(k,[(t[h]['hit1'],round(t[h]['mrr'],4),round(t[h]['prefix']['flip']*100,3),round(t[h]['copy']['flip']*100,3),[round(a,3) for a in t[h]['pool_slopes']],round(t[h]['margin'],3)) for h in ('0','1')],np.round(t['shift_prefix'],5))
    print(fixed,meta)
if __name__=='__main__':main()
