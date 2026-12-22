"""Planning approximations for a future single paired Hit@1 comparison. No unseen inputs."""
from math import ceil,sqrt
from statistics import NormalDist
from collections import defaultdict
from r5_audit import load,write,sha
from r5_score import gold_map


def plan(pred,y,group):
    values={i:int(a['FULL'][0]==y[i])-int(a['BASE'][0]==y[i]) for i,a in pred.items()}
    n=len(values)
    avg=sum(values.values())/n
    residual=defaultdict(float)
    for i,v in values.items():
        residual[group[i]]+=v-avg
    k=len(residual)
    scale=sum(s*s for s in residual.values())/n*k/(k-1)
    z=NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8)
    sizes=[3781,int(3781*n/1609)]
    return dict(n=n,groups=k,discordant=sum(map(abs,values.values())),scale=scale,se=sqrt(scale/n),
                z=z,n_required={str(d):ceil(scale*(z/d)**2) for d in (.005,.01,.02)},
                detectable={str(m):z*sqrt(scale/m) for m in sizes})


if __name__=='__main__':
    p=load('results/r5/new_partition.json')
    y,_=gold_map(p)
    pred=load('results/r5/new_predictions.json')['pred']
    out=plan(pred,y,p['group'])
    print(out)
    write('precision.json',dict(report=out,protocol=sha('reports/33-等预算结论与样本量估算方案.md'),
          script=sha('src/r5_precision.py'),source=sha('results/r5/new_predictions.json')))
