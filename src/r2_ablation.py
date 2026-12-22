"""Post-hoc separation of average vs. maximum effects. Same grouped folds."""
from pilot import load,save,ROOT,BUCKETS,records,norm,encode,sim,chain,np,digest,time,re
from r2_clones import set_columns
from r2_train import fit,predict
from pathlib import Path
C={'AVG':[0,1,2,3,4],'MAXSIM':[0,1,2,3,5],'UNIQUE':list(range(6)),'SET':list(range(6))}
def unique(cc,keys):
    representative={}
    for pos,key in enumerate(keys):representative.setdefault(key,pos)
    ix=list(representative.values()); mapping={k:i for i,k in enumerate(representative)}
    sub=set_columns(cc[np.ix_(ix,ix)]) if len(ix)>1 else np.zeros((1,2))
    return sub[[mapping[k] for k in keys]]

def price_audit(d):
    dup=diff=0
    for b in BUCKETS:
        for i,s in load('data/'+b+'.json').items():
            lines=re.split(r'(?m)^\d+\. ',s['prompt'].split('<candidates>')[1].split('</candidates>')[0])[1:]
            assert len(lines)==len(d[i][3])
            listed={}
            for t,line in zip(d[i][3],lines):
                assert '; Price: ' in line
                listed.setdefault(norm(t),[]).append(line.rsplit('; Price: ',1)[1].strip())
            for values in listed.values():
                if len(values)>1:
                    dup+=1;diff+=int(len(set(values))>1)
    return dict(repeated_title_groups=dup,multiple_display_prices=diff)

def main():
    start=time.perf_counter(); d=records()
    rows=load('results/r2/features.json')['rows']
    folds=load('results/r2/models.json')['models']['group']
    before=load('results/r2/group_predictions.json')
    y={i:x['answer'][0] for b in BUCKETS for i,x in load('data/'+b+'.json').items()}
    v=encode(chain.from_iterable([q]+h+c for b,q,h,c in d.values()),'dense')
    base={i:np.array(r['x']) for i,r in rows.items()}
    modified={}; matrices={}
    for i,(_,_,_,c) in d.items():
        cc=sim(v,c,c);matrices[i]=cc
        assert np.allclose(set_columns(cc),base[i][:,4:6],atol=1e-10,rtol=0)
        modified[i]=base[i].copy()
        modified[i][:,4:6]=unique(cc,rows[i]['tie'])
    out={}; weights={}
    for k,f in folds.items():
        tr=f['train'];weights[k]={}
        for m,cols in C.items():
            features=modified if m=='UNIQUE' else base
            model=fit([features[i] for i in tr],[y[i]-1 for i in tr],cols)
            weights[k][m]=model
            for i in f['validation']:
                x=features[i];tie=rows[i]['tie']
                order=predict(model,x,tie)
                if m=='SET':assert order==before[i]['SET']
                n=len(x);flips=[]
                if not rows[i]['dup']:
                    for j in range(n):
                        ix=list(range(n))+[j]
                        aug=matrices[i][np.ix_(ix,ix)]
                        xx=x.copy()
                        xx[:,4:6]=(unique(aug,tie+[tie[j]]) if m=='UNIQUE' else set_columns(aug))[:n]
                        if predict(model,xx,tie)[0]!=order[0]:flips.append(j+1)
                out.setdefault(i,{})[m]=dict(rank=order.index(y[i])+1,first=order[0],flips=flips)
    metrics={}
    for m in C:
        clean=[i for i in d if not rows[i]['dup']]
        hit=lambda i:out[i][m]['rank']==1
        metrics[m]=dict(hits=sum(hit(i) for i in d),clean_hits=sum(hit(i) for i in clean),
            dup_hits=sum(hit(i) for i in d if rows[i]['dup']),mrr=float(np.mean([1/out[i][m]['rank'] for i in d])),
            any_change=sum(bool(out[i][m]['flips']) for i in clean),
            uniform=float(np.mean([len(out[i][m]['flips'])/len(base[i]) for i in clean])),
            changed_from_set=sum(out[i][m]['first']!=out[i]['SET']['first'] for i in d))
    assert metrics['UNIQUE']['any_change']==0
    assert metrics['SET']['any_change']==197
    meta=dict(seconds=time.perf_counter()-start,script=digest(Path(__file__).read_bytes()),prices=price_audit(d))
    save('results/r2/ablation.json',dict(meta=meta,metrics=metrics,rows=out,weights=weights))
    print(meta,metrics)
if __name__=='__main__':main()
