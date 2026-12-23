"""Interval-increment adversaries and violations on small exact games."""
import unittest
from itertools import product
import numpy as np
from envelope import certificate, violation
from regret import Path
from test_regret import game


class TestEnvelope(unittest.TestCase):
    def test_interval_games(self):
        rng = np.random.default_rng(122)
        for _ in range(300):
            n = int(rng.integers(2, 9))
            x = np.cumsum(rng.integers(0, 5, n)).astype(float)
            q = rng.integers(-10, 11, n).astype(float)
            p = q+x
            pi = rng.dirichlet(np.ones(n))
            pi[pi < pi.max()/3] = 0.
            pi /= pi.sum()
            # Every choice of extreme slope for each interval, evaluated directly.
            slopes = np.array(list(product((0., 1.), repeat=n-1)))
            u = q+np.c_[np.zeros(len(slopes)), (slopes*np.diff(x)).cumsum(1)]
            z = rng.permutation(n)
            c = certificate(p[z], q[z], pi[z])
            self.assertAlmostEqual(c["envelope"], (u.max(1)-u@pi).max())
            self.assertLessEqual(c["envelope"], c["two"]+c["defect"]+1e-10)
            self.assertAlmostEqual(violation(p, q, u), 0.)
            # Represent each interval as one group to enumerate the full LP.
            increments = np.diff(x)[:, None]*(np.arange(n)[None, :] > np.arange(n-1)[:, None])
            t = np.stack([q+(n-1)*increments, np.broadcast_to(q, increments.shape)], axis=1)
            loss, optimum = game(t)
            optimal, cert = Path.from_table(t).hull()
            self.assertAlmostEqual(cert["value"], optimum)
            self.assertAlmostEqual((loss@optimal).max(), optimum)
            self.assertAlmostEqual(certificate(p, q, optimal)["defect"], 0.)
            extra = rng.integers(-9, 10, (5, n)).astype(float)
            eps = violation(p[z], q[z], extra[:, z])
            delta = extra[:, :, None]-extra[:, None, :]
            exact = (delta-np.maximum(p[:, None]-p, q[:, None]-q)).max()
            self.assertAlmostEqual(eps, exact)
            self.assertLessEqual((extra.max(1)-extra@pi).max(), c["envelope"]+eps+1e-10)

    def test_non_chain(self):
        t = np.stack([np.eye(3), np.zeros((3, 3))], axis=1)
        loss, optimum = game(t)
        self.assertAlmostEqual(optimum, 2/9)
        self.assertAlmostEqual((loss@np.full(3, 1/3)).max(), 2/9)
        with self.assertRaises(ValueError):
            Path.from_table(t)


if __name__ == "__main__":
    unittest.main()
