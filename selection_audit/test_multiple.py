import unittest
import numpy as np
from multiple import evaluate, sharp_example


class ManyScenarios(unittest.TestCase):
    def test_tight(self):
        for k in range(3, 33):
            for eta in (0., .375):
                a, b = sharp_example(k, eta)
                d = evaluate(a, b)
                self.assertAlmostEqual(d["value"], 1/(k-1))
                self.assertAlmostEqual(d["epsilon"], eta)
                self.assertAlmostEqual(d["worst"], 1+eta)
                self.assertAlmostEqual(d["bound"], d["worst"])
                np.testing.assert_allclose(d["witness"], [1/(k-1)]*(k-1)+[0., 0.], atol=1e-8)

    def test_random(self):
        rng = np.random.default_rng(159)
        for i in range(240):
            n, k = int(rng.integers(1, 12)), 2+i%8
            c = rng.integers(-8, 9, size=(k+3, n)).astype(float)
            if i%3 == 0:
                c += rng.normal(size=n)
            d = evaluate(c[:k], c[k:])
            self.assertGreaterEqual(d["bound"]+1e-8, d["worst"])
            self.assertGreaterEqual(d["worst"]+1e-8, d["value"])
            rows = c-c.min(1, keepdims=True)
            self.assertAlmostEqual((rows@d["witness"]).max(), d["worst"], places=7)

    def test_zero_and_ties(self):
        d = evaluate(np.zeros((4, 3)), [[1., 2., 0.]])
        self.assertEqual((d["value"], d["epsilon"], d["worst"]), (0., 2., 2.))


if __name__ == "__main__":
    unittest.main()
