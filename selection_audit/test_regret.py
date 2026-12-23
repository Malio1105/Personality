"""Full finite games as independent checks of the sparse solver."""
import unittest
from itertools import product
import numpy as np
from scipy.optimize import linprog
from regret import Path
from replay import score


def game(t):
    e, _, length = t.shape
    u = np.array([t[np.arange(e), bits].mean(axis=0) for bits in product((0, 1), repeat=e)])
    loss = u.max(axis=1, keepdims=True)-u
    lp = linprog(np.r_[np.zeros(length), 1.], A_ub=np.c_[loss, -np.ones(len(loss))],
                 b_ub=np.zeros(len(loss)), A_eq=[np.r_[np.ones(length), 0.]], b_eq=[1.],
                 method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return loss, lp.fun


class TestPath(unittest.TestCase):
    def test_deletions(self):
        y = np.array([0, 1, 0, 1, 1])
        z = np.array([.5, 0, 0, .5, 1])
        v, d = score(y, z)
        for j, expected in enumerate([v, *d]):
            use = np.arange(len(y)) != j-1
            hits = np.where(y[use, None], z[None, use], 1-z[None, use])
            m = np.diag(hits).mean()
            s = hits[~np.eye(len(hits), dtype=bool)].mean()
            np.testing.assert_allclose(expected, [m, m-s], atol=1e-13)

    def test_mixed_counterexample(self):
        t = np.array([[[.25, 1, 1], [.5, 1, 1]], [[1, 1, .75], [1, 1, .5]]])
        path = Path.from_table(t)
        pi = np.array([.5, 0., .5])
        self.assertAlmostEqual(max(v.max()-v@pi for v in (path.P, path.Q)), .25)
        self.assertAlmostEqual(path.respond(pi)[0], .3125)
        self.assertAlmostEqual(path.solve()[1]["upper"], 0.)

    def test_affine(self):
        rng = np.random.default_rng(871)
        e = np.repeat(np.arange(4), 6)
        y = np.tile([1, 1, -1, 1, 1, -1], 4)
        for trial in range(40):
            b = np.repeat([1, -1, 0, 2], 6).astype(float)
            a = rng.integers(-4, 5, len(y)).astype(float)
            if trial == 0:
                b[:] = 0
            path = Path.affine(e, y, a, b)
            vote = .5+.5*np.sign((a[:, None]+b[:, None]*path.alpha)*y[:, None])
            t = np.array([[vote[e == i].mean(0),
                           .5*(vote[(e == i) & (y > 0)].mean(0)+
                               vote[(e == i) & (y < 0)].mean(0))] for i in range(4)])
            loss, optimum = game(t)
            np.testing.assert_allclose(path.pure(), loss.max(0), atol=1e-12)
            random = rng.dirichlet(np.ones(path.L))
            self.assertAlmostEqual(path.respond(random)[0], (loss@random).max())
            best, j, w = path.adjacent()
            self.assertAlmostEqual(best, ((1-w)*loss[:, j]+w*loss[:, j+1]).max())
            pi, cert = path.solve()
            self.assertAlmostEqual((loss@pi).max(), optimum, places=8)
            self.assertLessEqual(cert["lower"], optimum+1e-8)
            self.assertGreaterEqual(cert["upper"], optimum-1e-8)
            self.verify_hull(path, loss, optimum)

    def verify_hull(self, path, loss, optimum):
        pi, cert = path.hull()
        self.assertLessEqual(np.count_nonzero(pi), 2)
        self.assertAlmostEqual(pi.sum(), 1.)
        self.assertGreaterEqual(pi.min(), 0.)
        for val in (cert["value"], cert["lower"], (loss@pi).max(), path.respond(pi)[0]):
            self.assertAlmostEqual(val, optimum, places=8)

    def test_hull_on_general_monotone_tables(self):
        rng = np.random.default_rng(115)
        for trial in range(500):
            n, length = rng.integers(1, 7), rng.integers(1, 14)
            q = rng.integers(-10, 11, size=(n, length))/21
            d = rng.integers(0, 4, size=q.shape).cumsum(1)/25
            if trial % 5 == 0:
                d[:] = 0
            if trial % 7 == 0:
                q = -d/2
            w = rng.dirichlet(np.ones(n))[:, None, None]
            t = n*w*np.stack([q+d, q], axis=1)
            t[::2] = t[::2, ::-1].copy()
            loss, optimum = game(t)
            self.verify_hull(Path.from_table(t), loss, optimum)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Path.from_table([[[0, 1, 0], [0, 0, 0]]])
        with self.assertRaises(ValueError):
            Path.affine([0, 0], [1, -1], [0, 1], [0, 1])


if __name__ == "__main__":
    unittest.main()
