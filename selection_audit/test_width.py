import unittest
import numpy as np
from scipy.optimize import linprog
from completion import differences, identify, max_width


def direct(d, variable):
    # Treat costs as free variables, optimizing the original difference for
    # each possible upper comparator, without constructing a maximizing offset.
    n = len(d)
    best = -np.inf
    for h in range(n):
        lhs, bounds = [], []
        for i in range(n):
            for g in range(n):
                row = np.zeros(2*n+1)
                row[:n] = -d[h]-d[:, i]
                row[n+h] += 1.
                row[n+g] -= 1.
                row[-1] = 1.
                lhs.append(row)
                bounds.append(-d[g, i])
        b = [(0., None)]*n + ([(0., None)] if variable else [(0., 0.)])*n + [(None, None)]
        lp = linprog(np.r_[np.zeros(2*n), -1.], A_ub=lhs, b_ub=bounds,
                     A_eq=[np.r_[np.ones(n), np.zeros(n+1)]], b_eq=[1.], bounds=b, method="highs")
        if not lp.success:
            raise ArithmeticError(lp.message)
        best = max(best, -lp.fun)
    return best


class WidthTests(unittest.TestCase):
    def test_variable(self):
        rng = np.random.default_rng(171)
        for j in range(60):
            n = j%6+1
            d = differences(rng.integers(-9, 10, size=(1+j%9, n)))
            for variable in [False, True]:
                w = max_width(d, variable_cost=variable)
                pi, b = w["pi"], w["offset"]
                low, high = identify(d+b[None, :]-b[:, None])
                actual = (high[1]@pi).max()-(low[1]@pi).max()
                self.assertAlmostEqual(actual, w["lower"])
                self.assertAlmostEqual(actual, w["upper"])
                self.assertAlmostEqual(actual, direct(d, variable))

    def test_examples(self):
        cube = ((np.arange(8)[:, None] >> np.arange(3)) & 1)
        d = abs(cube[:, None]-cube).sum(2)
        self.assertAlmostEqual(max_width(d, variable_cost=True)["upper"], 0.)
        line = np.arange(3)
        d = abs(line[:, None]-line)
        self.assertAlmostEqual(max_width(d, variable_cost=True)["upper"], 1.)
        self.assertAlmostEqual(max_width(d)["upper"], 0.)
        d = 1-np.eye(4)
        self.assertAlmostEqual(max_width(d, variable_cost=True)["upper"], 2/3)


if __name__ == "__main__":
    unittest.main()
