import unittest
from fractions import Fraction as F
from fee_identification import bounds, minimum_records
from rounding import amplification, line_design


def check_errors(test, d, edges, eps, exact):
    certificate = amplification(d,edges)
    n = len(d)
    lo,hi = [[[None]*n for _ in d] for _ in range(2)]
    for i,j in edges:
        lo[i][j],hi[i][j] = d[i][j]-eps,d[i][j]+eps
    b,u = bounds(lo,hi)
    for i in range(n):
        for j in range(n):
            for gap,key in ((u[i][j]-d[i][j],'upper'),(d[i][j]-b[i][j],'lower')):
                cap = certificate[key][i][j]*eps
                test.assertLessEqual(gap,cap)
                if exact:
                    test.assertEqual(gap,cap)


class RoundingTests(unittest.TestCase):
    def test_line(self):
        for n in range(2,22):
            d = [[abs(i*i-j*j)+3*(j-i) for j in range(n)] for i in range(n)]
            sparse = minimum_records(d)['records']
            fast = line_design(n)
            self.assertEqual(amplification(d,sparse)['factor'],n if n>=4 else 2)
            self.assertEqual(amplification(d,fast)['factor'],4 if len(fast)<n*(n-1) else 2)
            if n<=9:
                for e in (fast,sparse):
                    check_errors(self,d,e,F(1,100),True)
                    check_errors(self,d,e,7,False)

    def test_not_identifying(self):
        with self.assertRaises(ValueError):
            amplification([[0,1],[1,0]],[(0,1)])
        with self.assertRaises(ValueError):
            amplification([[0,-1],[1,0]],[(0,1),(1,0)])

    def test_directed_cycle(self):
        for n in range(3,10):
            d = [[(j-i)%n for j in range(n)] for i in range(n)]
            check_errors(self,d,minimum_records(d)['records'],F(1,100),True)


if __name__ == '__main__':
    unittest.main()
