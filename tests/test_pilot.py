from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pilot import *
from evaluate import ci
from controls import rotate
class Audit(unittest.TestCase):
    def test_development_only(self):
        d=records()
        self.assertEqual(len(d),274)
        self.assertEqual({int(i) for i in d},set(range(1,275)))
        rng=np.random.default_rng(SEED)
        rows=list(d.values())
        for i,j in enumerate(rotate(rows,rng)):
            self.assertNotEqual(i,j)
            self.assertEqual(rows[i][0],rows[j][0])
    def test_input(self):
        p='<history>\n1. Action type: view; Product name: alpha; Price: 90 usd\n</history><query>what</query><candidates>1. Product name: abc; Price: 3 usd\n2. Product name: item</candidates>'
        expected=('what',['alpha'],['abc','item'])
        self.assertEqual(parse(p),expected)
        self.assertEqual(parse(p+' answer 2'),expected)
        self.assertRaises(AssertionError,parse,p.replace('2. Product','3. Product'))
    def test_permutation_and_budgets(self):
        for _,q,h,c in list(records().values())[::11]:
            if len(set(map(norm,c)))<len(c):continue
            v=encode([q]+h+c,'bow')
            p=rank(v,q,h,c,c,'bow')['preds']
            r=rank(v,q,h,c[::-1],c,'bow')['preds']
            for name in p:
                self.assertEqual(p[name]['order'],[len(c)+1-j for j in r[name]['order']])
                self.assertEqual(p[name]['history'],r[name]['history'])
                if '_' in name:self.assertEqual(len(p[name]['history']),int(name[-1]))
    def test_scores(self):
        a=np.array([True,False,True]);b=np.array([False,True,False])
        comp=ci(['x','x','y'])(a,b)
        self.assertAlmostEqual(comp['delta'],1/3)
        self.assertEqual((comp['wins'],comp['losses']),(2,1))
        self.assertEqual(bm25('cat',['dog','cat']).argmax(),1)
    def test_outputs(self):
        controls=load('results/controls.json')
        self.assertEqual(controls['script'],digest((ROOT/'src/controls.py').read_bytes()))
        for mode in ('bow','dense'):
            folder='results/'+mode+'/'
            raw=load(folder+'predictions.json')
            ev=load(folder+'evaluation.json')
            self.assertEqual(raw['meta']['script'],digest((ROOT/'src/pilot.py').read_bytes()))
            self.assertEqual(ev['prediction_hash'],digest((ROOT/folder/'predictions.json').read_bytes()))
            g={i:x['answer'][0] for b in BUCKETS for i,x in load('data/'+b+'.json').items()}
            self.assertEqual(set(g),set(raw['rows']))
            for name,m in ev['metrics'].items():
                rr=[]
                for i,row in raw['rows'].items():
                    r=row['preds'][name]['order']
                    self.assertEqual(sorted(r),list(range(1,row['diag']['n']+1)))
                    rr.append(r.index(g[i])+1)
                self.assertAlmostEqual(m['mrr'],sum(1/x for x in rr)/len(rr))
                self.assertEqual(m['count'],rr.count(1))
                self.assertAlmostEqual(m['hit3'],sum(x<=3 for x in rr)/len(rr))
            if mode=='dense':
                for name in ('A1','B2'):
                    self.assertEqual(controls['report'][name]['hit1']['mean'],ev['metrics'][name+'_3']['hit1'])
    def test_sources(self):
        for path,expected in load("configs/inputs.json").items():
            self.assertEqual(digest((ROOT/path).read_bytes()),expected["sha256"])
if __name__=="__main__":unittest.main()
