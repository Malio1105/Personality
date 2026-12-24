"""Direct full games, independent order enumeration and a repair-distance LP."""
import itertools
import unittest
import numpy as np
from scipy.optimize import linprog
from compression import compress, directed, edges, gap, loss


def solve(u):
    a = u.max(1, keepdims=True)-u
    n = u.shape[1]
    lp = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[a, -np.ones(len(u))],
                 b_ub=np.zeros(len(u)), A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                 method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return lp.x[:-1], lp.fun


def signed_lp(g):
    # Explicit box variables, distinct from the column-generation implementation.
    n = g.shape[1]
    lp = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[-g, -np.ones(len(g))],
                 b_ub=-np.abs(g).sum(1), bounds=[(-1., 1.)]*n+[(0, None)], method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return lp.fun


def repair_lp(d):
    # Corrections to each endpoint have range <= t. Shift them separately
    # so both minima are zero. Corrected difference must be increasing.
    n = len(d)
    eye = np.eye(2*n)
    change = np.diff(eye[:n]-eye[n:], axis=0)
    rows = np.vstack([np.c_[-change, np.zeros(n-1)], np.c_[eye, -np.ones(2*n)]])
    lp = linprog(np.r_[np.zeros(2*n), 1.], A_ub=rows,
                 b_ub=np.r_[np.diff(d), np.zeros(2*n)], method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return lp.fun


class CompressionTests(unittest.TestCase):
    def test_uniform_gap(self):
        rng = np.random.default_rng(149)
        for i in range(240):
            u = rng.integers(-8, 9, (8, 1+i%10)).astype(float)
            if i%3 == 0:
                u[1] = u[0]
            if i%5 == 0:
                u[2:] = np.linspace(u[0], u[1], 6)
            p, q = u[:2]
            eps, h, j, shift = gap(u, p, q)
            for b in [shift, rng.normal(size=len(p)), shift+np.eye(len(p))[j]*.125]:
                pi, w = solve(u[:2]+b)
                _, v = solve(u+b)
                actual = ((u+b).max(1)-(u+b)@pi).max()
                self.assertLessEqual(w, v+1e-8)
                self.assertLessEqual(v, actual+1e-8)
                self.assertLessEqual(actual, w+eps+1e-8)
            self.assertAlmostEqual(((u+shift)[:, h]-(u+shift)[:, j]).max(), eps)
            self.assertAlmostEqual(actual, max(0., eps-.125))
            if eps > .125:
                self.assertGreater(v, 0.)

    def test_box(self):
        rng = np.random.default_rng(150)
        for trial in range(60):
            n = 2+trial%4
            v = rng.integers(-3, 4, (n, 4)).astype(float)
            if trial%7 == 0:
                v.sort(axis=0)
            a, cert = compress(v)
            self.assertLessEqual(abs(a).max(), 1+1e-10)
            brute = min(signed_lp(edges(v[list(order)]))
                        for order in itertools.permutations(range(n)) if order[0]<order[-1])
            self.assertLessEqual(cert["lower"], brute+1e-8)
            self.assertLessEqual(brute, cert["upper"]+1e-8)
            signs = np.array(list(itertools.product([-1., 1.], repeat=4)))
            u = np.vstack([v@a, -v@a, signs@v.T])
            self.assertAlmostEqual(gap(u, u[0], u[1])[0], cert["upper"])
            z = rng.uniform(-1, 1, (2, 4))
            table = np.vstack([z@v.T, signs@v.T])
            self.assertLessEqual(loss(edges(v), (z[0]-z[1])/2),
                                 gap(table, table[0], table[1])[0]+1e-9)
            _, lower, upper, _ = directed(edges(v))
            self.assertAlmostEqual(lower, signed_lp(edges(v)), places=7)
            self.assertAlmostEqual(lower, upper, places=7)

    def test_repair_distance(self):
        rng = np.random.default_rng(138)
        for i in range(120):
            d = rng.integers(-10, 11, 1+i%14).astype(float)
            self.assertAlmostEqual(repair_lp(d), (np.maximum.accumulate(d)-d).max()/2)

    def test_single_and_flat(self):
        for n in (1, 5):
            self.assertEqual(compress(np.zeros((n, 4)))[1]["upper"], 0.)


if __name__ == "__main__":
    unittest.main()
