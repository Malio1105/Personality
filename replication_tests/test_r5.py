"""Round 5 data isolation, no-refit replay, and an independent assignment statistic."""
import unittest
import sys
from pathlib import Path
from itertools import combinations
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r5_audit import load,sha,np,norm,observed,lookup
from r5_prepare import REG, read_new, trusted
from r5_train import design,train,rank
from r5_cross_score import labels,contrast,study
from r5_score import gold_map
from r3_split import val_rows
from pilot import records


def keys(row):
    _,q,h,c=row
    return norm(q),tuple(map(norm,h)),tuple(sorted(map(norm,c)))


class Replication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.p,cls.v=read_new()
        cls.raw=load('results/r5/new_predictions.json')
        cls.s=load('results/r5/new_scores.json')['report']
        cls.y,_=gold_map(cls.p)

    def test_overlap(self):
        old=[keys(r) for r in (records()|val_rows()).values()]
        val=[keys(r) for r in self.d.values()]
        for a,b in zip(zip(*old),zip(*val)):
            self.assertFalse(set(a)&set(b))
        self.assertEqual((len(self.d),len(set(self.p['group'].values()))),(1360,1253))
        ids=defaultdict(list)
        for i,r in self.d.items():ids[norm(r[1])].append(i)
        frequent={tuple(sorted(v)) for v in ids.values() if len(v)>1}
        self.assertEqual(frequent,{tuple(g['ids']) for g in self.raw['blocks']})
        self.assertEqual(len(frequent),76)
        overlap=[]
        for g in frequent:
            for i,j in combinations(g,2):
                overlap.append(len(set(map(norm,self.d[i][3]))&set(map(norm,self.d[j][3]))))
        self.assertEqual((len(overlap),sum(overlap),max(overlap)),(159,2,1))

    def test_sources(self):
        self.assertEqual(trusted(),self.p['files'])
        self.assertEqual(self.p['protocol'],sha(REG))
        for name,script in [('new_partition','r5_prepare'),('new_predictions','r5_predict'),
                            ('new_scores','r5_score'),('fit','r5_train')]:
            z=load('results/r5/'+name+'.json')
            self.assertEqual(z.get('meta',z)['script'],sha('src/'+script+'.py'))
        self.assertEqual(load('results/r5/new_scores.json')['source'],sha('results/r5/new_predictions.json'))
        self.assertEqual(self.raw['meta']['fit'],sha('results/r5/fit.json'))

    def test_scores_recomputed_from_vectors(self):
        for g in self.raw['blocks']:
            for i,r in zip(g['ids'],g['rows']):
                title=np.stack([self.v[i][t] for t in self.d[i][3]])
                for k,j in enumerate(g['ids']):
                    h=np.stack([self.v[j][t] for t in self.d[j][2]])
                    v=np.einsum('nd,md->nm',title,h).max(1)
                    np.testing.assert_allclose(v,r['scores']['full'][k],atol=1e-10,rtol=0)

    def test_independent_permutation_and_intervals(self):
        # For any reassignment, subtract the mean of all other histories
        # from the newly matched score, with equal weight per query.
        rng=np.random.default_rng(20261223)
        null=np.zeros((19999,2))
        obs=[]
        for g in self.raw['blocks']:
            n=len(g['ids'])
            tables=[]
            for i,row in zip(g['ids'],g['rows']):
                x=np.array(row['scores']['full'])
                y=self.y[i]
                pool=x.mean(1)
                margin=(x[:,y]-pool)*len(x[0])/(len(x[0])-1)
                tables.append(np.column_stack([pool,margin]))
            a=np.stack(tables)
            diffs=np.stack([a[:,j]-np.delete(a,j,axis=1).mean(1) for j in range(n)],axis=1)
            obs.append(np.mean([diffs[j,j] for j in range(n)],axis=0))
            perm=np.argsort(rng.random((19999,n)),axis=1)
            null+=sum(diffs[j,perm[:,j]] for j in range(n))/n
        scores=np.array(obs)
        indices=rng.integers(len(scores),size=(10000,len(scores)))
        counts=np.stack([np.bincount(i,minlength=len(scores)) for i in indices])
        lo,hi=np.percentile(counts@scores/len(scores),[2.5,97.5],axis=0)
        for j,key in enumerate(['pool','margin']):
            v=self.s['full']['stats'][key]
            np.testing.assert_allclose(v['delta'],[scores[:,j].mean(),lo[j],hi[j]],atol=1e-10)
            tail=sum(abs(null[:,j])>=abs(scores[:,j].sum())-1e-10)
            self.assertAlmostEqual(v['p'],(1+tail)/20000)

    def test_contrast_invariance(self):
        for b in self.raw['blocks']:
            m=study(b,self.y,'full',False)
            p=np.arange(len(m))
            shift=p[:,None,None]*.75+p[None,:,None]*.5
            np.testing.assert_allclose(contrast(m,p),contrast(m+shift,p),atol=1e-12)
            np.testing.assert_allclose(contrast(m,p),contrast(m[::-1,::-1],p),atol=1e-12)

    def test_fits(self):
        a,b=observed()
        d=a|b
        x=design(d,lookup(a,b))
        y=labels()
        saved=load('results/r5/fit.json')
        seen=[]
        for fold in saved['folds'].values():
            tr,te=fold['train'],fold['test']
            self.assertFalse({saved['group'][i] for i in tr}&{saved['group'][i] for i in te})
            self.assertEqual(set(tr)|set(te),set(d))
            model=train(tr,x,y)
            for i in te:self.assertEqual(rank(x[i],d[i][3],model),saved['predictions'][i])
            seen.extend(te)
        self.assertEqual(sorted(seen),sorted(d))
        fitted=train(list(d),x,y)
        for k,m in fitted.items():
            np.testing.assert_allclose(m['weight'],saved['model'][k]['weight'],atol=1e-9)

    def test_full_rankings(self):
        model=load('results/r5/fit.json')['model']
        x=design(self.d,self.v)
        for i,r in self.d.items():
            self.assertEqual(rank(x[i],r[3],model),self.raw['pred'][i])
        for m,v in self.s['ranking']['metrics'].items():
            rr=np.array([self.raw['pred'][i][m].index(self.y[i])+1 for i in self.d])
            self.assertEqual(sum(rr==1),v['count'])
            self.assertAlmostEqual((1/rr).mean(),v['mrr'])
            self.assertAlmostEqual((rr<=3).mean(),v['hit3'])


if __name__=='__main__':
    unittest.main()
