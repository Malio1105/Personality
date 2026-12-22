from pilot import load,save,BUCKETS,Counter,digest,ROOT

def audit():
    readers=load('configs/r2_readers.json')
    view=load('results/r2/blind.json')
    key=load('results/r2/audit_key.json')
    assert len(key)==len(view)==readers['n']==34
    gold={i:x['answer'][0] for b in BUCKETS for i,x in load('data/'+b+'.json').items()}
    report={}
    for subset in ('all','flip','same'):
        pairs=Counter();agreed=[];matched=[]
        for r in view:
            k=str(r['case'])
            entry=key[k]
            if subset!='all' and entry['discordant']!=(subset=='flip'):continue
            judgments=[]
            for who in ('a','b'):
                code=readers[who].get(k,[readers['default']])
                if code[0] in ('L','R'):assert 1<=code[1]<=len(r['evidence'])
                judgments.append(code[0])
            a,b=judgments
            pairs[a+b]+=1
            if a==b and a in ('L','R'):
                agreed.append(k)
                if entry['pair']['LR'.index(a)]==gold[entry['id']]:matched.append(k)
        n=sum(pairs.values())
        po=sum(v for k,v in pairs.items() if k[0]==k[1])/n
        pe=sum(sum(v for k,v in pairs.items() if k[0]==x)*sum(v for k,v in pairs.items() if k[1]==x) for x in 'LRNCU')/n**2
        report[subset]=dict(n=n,pairs=pairs,agreement=po,kappa=(po-pe)/(1-pe) if pe<1 else None,
                            directional=agreed,directional_gold=matched)
    return report
if __name__=='__main__':
    out=audit(); print(out)
    save('results/r2/audit.json',dict(report=out,sha256={p:digest((ROOT/p).read_bytes()) for p in
          ('configs/r2_readers.json','results/r2/blind.json','results/r2/audit_key.json')}))
