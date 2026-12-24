"""Independent LP and support-enumeration checks for partial information."""
import unittest
from itertools import product
import numpy as np
from scipy.optimize import linprog
from completion import differences
from partial import envelopes, interval, upper_risk


def direct(lo, hi, p):
    # For every lower observation solve for its own nonnegative witness.
    # Minimization permits shifting that witness to have minimum zero.
    n = len(p)
    a = np.eye(n)[None, :, :] - np.eye(n)[:, None, :]
    mask = np.isfinite(hi)
    low = 0.
    for i, j in zip(*np.where(np.isfinite(lo) | np.eye(n, dtype=bool))):
        row = np.vstack([a[mask], -a[i, j]])
        rhs = np.r_[hi[mask], -lo[i, j] if i != j else 0.]
        lp = linprog(p, A_ub=row, b_ub=rhs, method='highs')
        if not lp.success:
            raise ArithmeticError(lp.message)
        low = max(low, lp.fun)
    high = 0.
    for e in np.eye(n):
        lp = linprog(e-p, A_ub=a[mask], b_ub=hi[mask], method='highs')
        if lp.status == 3:
            return low, np.inf
        if not lp.success:
            raise ArithmeticError(lp.message)
        high = max(high, -lp.fun)
    return low, high


def supports(d, value):
    # Exponential independent check. Look for a dual with exactly this support.
    n = len(d)
    for used in product([False, True], repeat=n):
        m = sum(used)
        if m == 0:
            continue
        b = d[list(used)]
        b = b[:, np.isfinite(b).all(0)]
        a = np.vstack([np.c_[-b.T, np.zeros(b.shape[1])], np.c_[-np.eye(m), np.ones(m)]])
        lp = linprog(np.r_[np.zeros(m), -1.], A_ub=a,
                     b_ub=np.r_[np.full(b.shape[1], -value), np.zeros(m)],
                     A_eq=[np.r_[np.ones(m), 0.]], b_eq=[1.], method='highs')
        if lp.success and -lp.fun > 1e-8:
            return True
    return False


class PartialTests(unittest.TestCase):
    def test_one_way(self):
        for a in (1., 0., -1.):
            lo = np.array([[0., a], [-np.inf, 0.]])
            hi = np.array([[0., a], [np.inf, 0.]])
            low, high, closed = interval(lo, hi)
            self.assertAlmostEqual(low[2]['upper'], 0.)
            self.assertAlmostEqual(high[2]['lower'], max(0., a))
            self.assertEqual(closed, a <= 0.)
            self.assertTrue(np.isinf(upper_risk(high[1], [.5, .5])))
            self.assertEqual(upper_risk(high[1], [0., 1.]), max(a, 0.))
        for q in (1., 7., 1000.):
            d = np.array([[0., 1.], [q, 0.]])
            _, high, closed = interval(d, d)
            self.assertTrue(closed)
            self.assertAlmostEqual(high[2]['lower'], q/(1+q))
        self.assertIsNone(interval(np.full((3, 3), -np.inf),
                                   np.full((3, 3), np.inf))[1])

    def test_impossible(self):
        with self.assertRaises(ValueError):
            envelopes([[-np.inf]*2]*2, [[0., -2.], [1., 0.]])
        lo = np.full((3, 3), -np.inf)
        lo[0, 2] = 3.
        with self.assertRaises(ValueError):
            envelopes(lo, [[0., 1., 5.], [5., 0., 1.], [5., 5., 0.]])
        with self.assertRaises(ValueError):
            envelopes([[0.]], [[np.nan]])

    def test_support_and_independent_lp(self):
        rng = np.random.default_rng(184)
        for t in range(120):
            n = 2+t%4
            c = rng.integers(-9, 10, (1+t%6, n))
            d = differences(c)
            hi = np.where(rng.random(d.shape) < .55, d+rng.integers(0, 4, d.shape), np.inf)
            lo = np.where(rng.random(d.shape) < .45, d-rng.integers(0, 4, d.shape), -np.inf)
            if t%7 == 0:
                lo = hi = d
            low, high, closed = interval(lo, hi)
            table, u = envelopes(lo, hi)
            self.assertTrue((differences(table) >= lo).all())
            self.assertTrue((differences(table) <= hi).all())
            if high is not None:
                self.assertEqual(closed, supports(u, high[2]['upper']))
                self.assertLessEqual(low[2]['upper'], high[2]['lower']+1e-8)
            p = rng.dirichlet(np.ones(n))
            points = [p, high[0] if high else low[0]]
            for pi in points:
                left, right = direct(lo, hi, pi)
                self.assertAlmostEqual(left, max(table@pi))
                self.assertAlmostEqual(right, upper_risk(u, pi))
            l, h = envelopes(d, d)
            np.testing.assert_allclose(l, d.max(0)[:, None]-d.T)
            self.assertLessEqual(max(h@p), (n-1)*max(l@p)+1e-9)

    def test_subset_tightness(self):
        for n in range(2, 21):
            d = 1.-np.eye(n)
            l, h = envelopes(d, d)
            for s in range(1, n+1):
                p = (np.arange(n) < s)/s
                self.assertAlmostEqual(max(h@p), min(n-1, s)*max(l@p))


if __name__ == '__main__':
    unittest.main()
