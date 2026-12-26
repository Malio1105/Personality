"""Check the graph formulas with independent finite games and edge perturbations."""
from fractions import Fraction as F
from math import inf
import unittest
import numpy as np
from completion import identify
from partial import interval
from fee_identification import bounds, minimum_records, probe, restrict


class FeeTests(unittest.TestCase):
    def test_path_and_clones(self):
        for points, size in [([0],0), ([1,4],2), ([0,1,3,8],8),
                             ([2,2,2],3), ([0,0,1,2,2],10)]:
            d = [[abs(i-j)+2*(j-i) for j in points] for i in points]
            records = minimum_records(d)['records']
            self.assertEqual(len(records), size)
            obs = restrict(d, records)
            self.assertEqual(bounds(obs,obs), (d,d))
            for e in records:
                obs = restrict(d, set(records)-{e})
                b,u = bounds(obs,obs)
                self.assertNotEqual(b,u)

    def test_need_both_edge_types(self):
        d = [[0,1,2],[1,0,1],[2,1,0]]
        result = minimum_records(d)
        self.assertEqual(len(result['indivisible']),4)
        self.assertEqual(len(result['maximal']),2)
        obs = restrict(d,result['indivisible'])
        b,u = bounds(obs,obs)
        self.assertEqual(u,d)
        self.assertLess(b[0][2],d[0][2])
        self.assertGreater(probe(d,obs,obs)['expansion'],0)

    def test_probe_by_games(self):
        rng = np.random.default_rng(221)
        for t in range(80):
            n = 2+t%6
            c = rng.integers(-20,21,(1+t%8,n))
            d = (c[:,None,:]-c[:,:,None]).max(axis=0)
            lo = d-rng.integers(0,10,(n,n))
            hi = d+rng.integers(0,10,(n,n))
            hit = probe(d,lo,hi)
            if hit is None:
                self.assertEqual(bounds(lo,hi)[0],d.tolist())
                continue
            fees = np.array(hit['fees'],float)
            self.assertGreaterEqual(fees.min(),0)
            self.assertLessEqual(max(hit['fees']),max(map(max,bounds(lo,hi)[1])))
            shift = fees[None,:]-fees[:,None]
            a,b,closed = interval(lo+shift,hi+shift)
            x,y = identify(d+shift)
            self.assertTrue(closed)
            self.assertAlmostEqual(a[2]['lower'],0)
            self.assertAlmostEqual(b[2]['upper'],float(hit['observed'][1]))
            for game in [x,y]:
                self.assertAlmostEqual(game[2]['upper'],float(hit['reference']))
            # Exact check for gap >= (sqrt(5)-1)*diameter/8.
            gap, width = hit['expansion'], hit['diameter']
            self.assertGreaterEqual((8*gap+width)**2,5*width**2)

    def test_sharp_families(self):
        for n in range(3,18):
            a = 3*(1-np.eye(n,dtype=int))
            d = 2*(1-np.eye(n,dtype=int))+2*np.roll(np.eye(n,dtype=int),1,axis=1)
            lo,hi = np.minimum(a,d),np.maximum(a,d)
            low = interval(lo,hi)[0][2]['lower']
            self.assertLessEqual(low,3/n+1e-9)
            self.assertAlmostEqual(identify(d)[0][2]['upper'],2)
        # Convergents bracketing the sharp lower ratio.
        for x in (F(309,1000), F(309016994,10**9)):
            d = [[0,x],[x,0]]
            hit = probe(d,[[None]*2 for _ in range(2)],[[0,F(1,2)],[F(1,2),0]])
            self.assertEqual(hit['expansion'],max(x/2,F(1,4)-x*x))
            self.assertLess(float(hit['expansion']),.15453)

    def test_insufficient_fee_budget(self):
        for k in range(6):
            lo = np.array([[0,k],[-k,0]])
            hi = np.array([[0,k+1],[-k,0]])
            for t in range(-k,k+1):
                shift = np.array([[0,t],[-t,0]])
                self.assertEqual(interval(lo+shift,hi+shift)[1][2]['upper'],0)
            self.assertGreater(probe(hi,lo,hi)['expansion'],0)

    def test_invalid_and_missing(self):
        empty = [[None]*2 for _ in range(2)]
        b,u = bounds(empty,empty)
        self.assertEqual((b[0][1],u[0][1]),(-inf,inf))
        for bad in [[[0,-3],[1,0]],[[0,5],[2,1]],[[0,1.],[1,0]]]:
            with self.assertRaises(ValueError):
                minimum_records(bad)
        with self.assertRaises(ValueError):
            probe([[0,2],[2,0]],empty,[[0,1],[2,0]])


if __name__ == '__main__':
    unittest.main()
