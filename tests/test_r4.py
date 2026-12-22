from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r3_common import *
from r3_score import join
from r3_encode import validation,vectors
from r4_pool import stack_features,POOL
from r4_signal_score import measures
from r4_signal import action_tags
class Mechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.part,cls.y=join()
    def test_aggregators(self):
        z=np.array([[1.,.3,.8],[.3,1.,.7],[.8,.7,1.]])
        x=np.zeros((3,9));x[:,4:6]=set_columns(z)
        out=stack_features(x,z,z,np.zeros(3))
        self.assertTrue(np.all(np.diff(out[:,:,[9,11,12,13,10]],axis=2)>=-1e-12))
        for j in range(3):
            for i in range(3):
                v=np.append(np.delete(z[i],i),z[i,j])
                self.assertAlmostEqual(out[j+1,i,12],np.log(np.mean(np.exp(v*8)))/8)
    def test_pool_replay(self):
        a=load(OUT+'pool_predictions.json')
        s=load(OUT+'pool_scores.json')
        self.assertEqual(a['meta']['script'],sha('src/r4_pool.py'))
        self.assertEqual(s['meta']['source'],sha(OUT+'pool_predictions.json'))
        for k in POOL:
            for h in ('0','1'):
                m=k+h
                correct=sum(x[m]['order'][0]==self.y[i] for i,x in a['rows'].items())
                self.assertEqual(s['table'][k][h]['hit1'],correct)
                for cond in ('copy','prefix','foreign'):
                    avg=np.mean([np.mean(np.array(x[m][cond])!=x[m]['order'][0]) for x in a['rows'].values() if cond in x[m]])
                    self.assertAlmostEqual(s['table'][k][h][cond]['flip'],avg)
        for name,x in s['fixed'].items():
            self.assertLessEqual(x['flip']+x['certified_stable'],1+1e-10)
    def test_swap(self):
        a=load(OUT+'swap_predictions.json')
        s=load(OUT+'swap_scores.json')
        self.assertEqual(a['meta']['script'],sha('src/r4_swap.py'))
        self.assertEqual(s['source'],sha(OUT+'swap_predictions.json'))
        d=validation()
        for i,r in a['rows'].items():
            self.assertEqual(r['orders'][0],self.p[i]['base']['HIST'])
            self.assertEqual(r['donors'][0],i)
            self.assertEqual(len(r['regimes']['near']),10)
            for mode,indices in r['regimes'].items():
                for k in indices:
                    t=r['donors'][k]
                    self.assertNotEqual(t,i)
                    if mode=='same':self.assertEqual(norm(d[i][1]),norm(d[t][1]))
                    else:self.assertNotEqual(self.part[i]['g'],self.part[t]['g'])
                    if mode=='bucket':self.assertEqual(d[i][0],d[t][0])
        for mode,report in s['report'].items():
            rates=[np.mean([r['orders'][k][0]==self.y[i] for k in r['regimes'][mode]]) for i,r in a['rows'].items() if r['regimes'][mode]]
            self.assertAlmostEqual(np.mean(rates),report['stats']['mismatch']['hit1'])
    def test_signal(self):
        self.assertAlmostEqual(measures(np.array([1.,1.,1.]),2)[0],.5)
        self.assertAlmostEqual(measures(np.array([0.,1.,1.]),2)[0],.75)
        index=load(OUT+'signal_index.json')
        s=load(OUT+'signal_scores.json')
        self.assertEqual(index['meta']['array'],sha(OUT+'signal.npy'))
        self.assertEqual(index['meta']['script'],sha('src/r4_signal.py'))
        self.assertEqual(s['meta']['index'],sha(OUT+'signal_index.json'))
        x=np.load(ROOT/OUT/'signal.npy',allow_pickle=False)
        self.assertEqual(sum(r['n'] for r in index['rows'].values()),x.size)
        d=validation();v,_=vectors(d);a=action_tags(d)
        for i in list(d)[::17]:
            r=index['rows'][i]
            b=x[r['offset']:r['offset']+r['n']].reshape(r['shape'])
            _,q,h,c=d[i]
            np.testing.assert_allclose(b[0,1],sim(v,h,c).max(0),atol=1e-9)
            buy=[t for t,act in zip(h,a[i]) if act in ('order product','add product to cart')]
            if buy:np.testing.assert_allclose(b[0,2],sim(v,buy,c).max(0),atol=1e-9)
            np.testing.assert_allclose(b[:,0],b[:,7])
        for part in s['report'].values():
            for row in part['table'].values():
                self.assertAlmostEqual(row['auc_matched']-row['auc_wrong'],row['delta_auc'][0])
if __name__=='__main__':unittest.main()
