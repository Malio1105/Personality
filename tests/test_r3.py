"""Independent accounting checks. No fitting, calls to external services or writes."""
from pathlib import Path
import unittest,sys,math
from collections import defaultdict, Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r3_common import ROOT,load,OUT,sha,VAL,records,norm,np,collapsed,BUCKETS
from r3_split import val_rows,component_map
from r3_encode import validation,vectors
from r3_score import join
from r3_predict import calculate
from pilot import encode

class ExternalBuckets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.part,cls.y=join()
        cls.s=load(OUT+'scores.json')
        cls.d=val_rows()
        cls.ids=[i for i in cls.p if 'prefix' in cls.p[i]]
    def test_isolation(self):
        old=records()
        def keys(row):
            _,q,h,c=row
            return norm(q),tuple(map(norm,h)),tuple(sorted(map(norm,c)))
        old_keys=list(map(keys,old.values()))
        seen=[set(x) for x in zip(*old_keys)]
        self.assertEqual(len(self.d),578)
        self.assertEqual(len(self.ids),511)
        self.assertEqual(len(self.p),534)
        for i,row in self.d.items():
            vals=keys(row)
            self.assertFalse(any('\n' in t for t in vals[1]+vals[2]))
            if i in self.p:self.assertTrue(all(k not in s for s,k in zip(seen,vals)))
            else:self.assertTrue(any(k in s for s,k in zip(seen,vals)))
        self.assertEqual(len(self.d[str(851).zfill(19)][2]),60)
        graph={'a':('b','q',['u'],['1','1','2']),'b':('b','r',['u'],['3']),
               'c':('b','r',['v'],['2']),'d':('b','s',['w'],['2','1','1']),
               'e':('b','t',['x'],['1','2'])}
        g,_=component_map(graph)
        self.assertEqual(len({g[x] for x in 'abcd'}),1)
        self.assertNotEqual(g['a'],g['e'])
    def test_cluster_ids_independent(self):
        # Build graph with tuple keys, not production serialization/union-find.
        adjacency=defaultdict(set)
        for i in self.p:
            _,q,h,c=self.d[i]
            for k in [('q',norm(q)),('h',tuple(map(norm,h))),('c',tuple(sorted(map(norm,c))))]:
                adjacency[k].add(i)
        edges=defaultdict(set)
        for members in adjacency.values():
            for i in members:edges[i].update(members)
        pending=set(self.p);components=[]
        while pending:
            stack=[pending.pop()];out=set(stack)
            while stack:
                fresh=edges[stack.pop()]&pending
                pending-=fresh;out|=fresh;stack.extend(fresh)
            components.append(out)
        self.assertEqual(len(components),self.s['all']['clusters'])
        self.assertEqual(sum(bool(g.intersection(self.ids)) for g in components),self.s['clean']['clusters'])
        for group in components:self.assertEqual(len({self.part[i]['g'] for i in group}),1)
    def test_hashes(self):
        z=load(OUT+'models.json')
        self.assertEqual(z['meta']['protocol'],sha('reports/14-独立验证前冻结协议.md'))
        self.assertEqual(z['meta']['script'],sha('src/r3_common.py'))
        self.assertEqual(z['meta']['original'],sha('results/r2/models.json'))
        self.assertEqual(z['meta']['train'],{b:sha('data/'+b+'.json') for b in BUCKETS})
        self.assertEqual(self.s['meta']['predictions'],sha(OUT+'predictions.json'))
        self.assertEqual(self.s['meta']['script'],sha('src/r3_score.py'))
        for path in ('r3_split','r3_encode','r3_decompose'):
            name={'r3_split':'partition','r3_encode':'vectors','r3_decompose':'decomposition'}[path]
            record=load(OUT+name+'.json')
            meta=record if path=='r3_encode' else record['meta']
            self.assertEqual(meta['script'],sha('src/'+path+'.py'))
    def test_perturbations(self):
        for i in self.ids:
            row=self.p[i];n=len(self.d[i][3])
            self.assertEqual(len(row['similarity']),n)
            for cond in ('copy','prefix','foreign'):
                for m,orders in row[cond].items():
                    self.assertEqual(len(orders),1 if cond=='foreign' else n)
                    for order in orders:
                        self.assertEqual(sorted(order),list(range(1,n+1)))
                        if m=='Q' or (m.startswith('U') and cond=='copy'):
                            self.assertEqual(order,row['base'][m])
            other,idx=row['other']
            self.assertEqual(self.d[i][0],self.d[other][0])
            self.assertNotEqual(norm(self.d[i][1]),norm(self.d[other][1]))
            self.assertNotIn(norm(self.d[other][3][idx-1]),set(map(norm,self.d[i][3])))
    def test_direct_primary_endpoint(self):
        before=[];after=[];groups=[]
        for i in self.ids:
            r=self.p[i]; target=self.y[i]
            before.append(int(r['base']['HIST'][0]==target)-int(r['base']['SET'][0]==target))
            rates={m:sum(order[0]==target for order in r['prefix'][m])/len(self.d[i][3]) for m in ['HIST','SET']}
            after.append(rates['HIST']-rates['SET'])
            groups.append(self.part[i]['g'])
        t=self.s['prefix']['contrasts']['HIST-SET']
        self.assertAlmostEqual(t['after'],math.fsum(after)/len(after))
        self.assertAlmostEqual(t['before'],sum(before)/len(before))
        self.assertAlmostEqual(t['delta'][0],t['after']-t['before'])
        # Same resampling seed, independent implementation via draw multiplicity weights.
        grid=sorted(set(groups))
        ix=np.array([grid.index(g) for g in groups])
        select=np.random.default_rng(20261222).integers(0,len(grid),(10000,len(grid)),dtype=np.int32)
        values=np.array(after)-before
        means=[]
        for sample in select:
            w=np.bincount(sample,minlength=len(grid))[ix]
            means.append(np.dot(w,values)/sum(w.tolist()))
        np.testing.assert_allclose(np.quantile(means,[.025,.975]),t['delta'][1:],atol=1e-12)
        self.assertEqual(t['decision'],'uncertain')
    def test_replay(self):
        d=validation();v,p=vectors(d)
        models=load(OUT+'models.json')['models']
        lex=encode(v.keys(),'bow')
        for i in self.ids[::43]:
            row=calculate(i,d,v,p,lex,models,True)
            for k in ('base','copy','prefix','foreign'):self.assertEqual(row[k],self.p[i][k])
        keys=['A','a!','B','C']
        v=np.random.default_rng(1).normal(size=(4,9))
        x=v@v.T
        np.testing.assert_allclose(collapsed(x,keys),collapsed(x[::-1,::-1],keys[::-1])[::-1])
    def test_decomposition(self):
        d=load(OUT+'decomposition.json')
        for mode in ('prefix','copy'):
            m=d['results'][mode]
            self.assertAlmostEqual(m['shift']['total'][0],self.s[mode]['contrasts']['HIST-SET']['delta'][0])
            self.assertAlmostEqual(m['shift']['total'][0],m['shift']['refit'][0]+m['shift']['history'][0])
            self.assertAlmostEqual(sum(v for k,v in m['switch'].items() if k.endswith('_prob')),1.)
            self.assertAlmostEqual(sum(v for k,v in m['switch'].items() if k.endswith('_change')),self.s[mode]['contrasts']['HIST-SET']['changed'])
if __name__=='__main__':unittest.main()
