import unittest
import numpy as np
from completion import differences, complete, identify
from multiple import evaluate


class CompletionTests(unittest.TestCase):
    def test_identity(self):
        for k in range(2, 33):
            a = np.eye(k)
            pi, rows, cert = complete(differences(a))
            np.testing.assert_allclose(rows, 1-a, atol=1e-12)
            np.testing.assert_allclose(pi, 1/k, atol=1e-9)
            self.assertAlmostEqual(cert["upper"], 1-1/k)
            low, high = identify(rows)
            self.assertAlmostEqual(low[2]["lower"], 1/k)
            self.assertAlmostEqual(high[2]["upper"], 1-1/k)

    def test_identification(self):
        rng = np.random.default_rng(166)
        for j in range(180):
            n, m = 1+j%9, 1+j%13
            c = rng.integers(-20, 21, (m, n)).astype(float)
            if j%3 == 0:
                c += 50*np.arange(n)
            d = differences(c)
            low, high = identify(d)
            for _, table, _ in (low, high):
                np.testing.assert_allclose(differences(table), d, atol=1e-10)
            value = evaluate(c if m > 1 else np.vstack([c, c]), c[:1])["value"]
            self.assertLessEqual(low[2]["lower"], value+1e-8)
            self.assertGreaterEqual(high[2]["upper"]+1e-8, value)
            for pi in (low[0], high[0], rng.dirichlet(np.ones(n))):
                actual = ((c-c.min(1, keepdims=True))@pi).max()
                self.assertLessEqual((low[1]@pi).max(), actual+1e-8)
                self.assertLessEqual(actual, (high[1]@pi).max()+1e-8)
                self.assertAlmostEqual((high[1]@pi).max(),
                                       ((d-d.min(1, keepdims=True))@pi).max())
            t = rng.random()
            intermediate = ((1-t)*low[1][:, None]+t*high[1][None, :]).reshape(-1,n)
            np.testing.assert_allclose(differences(intermediate), d, atol=1e-10)

    def test_random(self):
        rng = np.random.default_rng(163)
        for j in range(240):
            n, k = 1+j%9, 2+j%7
            c = rng.integers(-6, 7, (k, n)).astype(float)
            if j%4 == 0:
                c += 20*np.arange(n)
            d = differences(c)
            eps = 0. if j%2 else .25
            pi, a, cert = complete(d, eps)
            all_rows = np.vstack([c, a])
            np.testing.assert_allclose(differences(all_rows), a, atol=1e-10)
            normal = all_rows-all_rows.min(1, keepdims=True)
            for prob in [pi, rng.dirichlet(np.ones(n))]:
                self.assertAlmostEqual((a@prob).max(), (normal@prob).max())
            d2 = evaluate(all_rows, c)
            self.assertAlmostEqual(d2["value"], cert["upper"])
            if k == 2 and eps == 0:
                self.assertAlmostEqual(evaluate(c, a)["value"], d2["value"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            complete([[0, -2], [0, 0]])


if __name__ == "__main__":
    unittest.main()
