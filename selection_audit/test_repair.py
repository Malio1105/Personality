import unittest
import numpy as np
from repair import repair, full_regret
from test_regret import game


class TestRepair(unittest.TestCase):
    def test_irregular(self):
        rng = np.random.default_rng(138)
        for trial in range(160):
            t = rng.integers(-10, 11, (rng.integers(1, 7), 2, rng.integers(1, 13)))/11.
            if trial % 10 == 0:
                t.fill(.5)
            if trial % 10 == 1:
                t[:, 0] = t[:, 1]+np.arange(t.shape[-1])
            loss, optimum = game(t)
            sample = rng.dirichlet(np.ones(t.shape[-1]))
            self.assertAlmostEqual(full_regret(t, sample), (loss@sample).max())
            for sym in (False, True):
                pi, c = repair(t, sym)
                self.assertAlmostEqual(c["original"], (loss@pi).max())
                self.assertLessEqual(c["lower"], optimum+1e-8)
                self.assertLessEqual(c["original"]-optimum, c["excess_bound"]+1e-8)
                self.assertLessEqual(abs(c["repaired"]-optimum), c["excess_bound"]/2+1e-8)
                self.assertAlmostEqual(c["excess_bound"], c["mean_defect"]*(1 if sym else 2))


if __name__ == "__main__":
    unittest.main()
