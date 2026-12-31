"""Regression checks for the optional CPU backend."""
import unittest
import numpy as np
import IA_A as e
from cpu_lab import Decoder, Kernel


class TestCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = Kernel('int8')
        except (OSError, AttributeError) as exc:
            raise unittest.SkipTest("Build cpu.c and w8.c first") from exc
        if not cls.kernel.isa:
            raise unittest.SkipTest("Unsupported CPU")

    def test_integer_reference(self):
        rng = np.random.default_rng(7)
        for m, n, k in [(1, 5636, 576), (2, 576, 1536), (5, 1536, 576), (32, 16, 64)]:
            x = rng.standard_normal((m, k), dtype=np.float32)
            q = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
            s = rng.random(n, dtype=np.float32)
            w = e.Wq8(q, s)
            sx = np.max(abs(x), axis=1, keepdims=True)/np.float32(127)
            a = np.rint(x/sx).astype(np.int32)
            expected = (a @ q.astype(np.int32).T).astype(np.float32)*sx*s
            reuse = []
            for _ in range(2):
                np.testing.assert_array_equal(self.kernel.project(x, w, reuse), expected)
            np.testing.assert_array_equal(self.kernel.project(x*0, w), np.zeros((m, n)))

    def test_fused(self):
        rng = np.random.default_rng(12)
        x = rng.standard_normal(576, dtype=np.float32)
        w = e.Wq8(rng.integers(-128, 128, (576, 576), dtype=np.int8),
                   rng.random(576, dtype=np.float32)/127)
        expected = x @ w.T
        got = Kernel('fused').project(x, w)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=2e-5)

    def test_fallback(self):
        w = e.Wq8(np.ones((2, 64), np.int8), np.ones(2, np.float32))
        self.assertIsNone(self.kernel.project(np.full(64, np.nan, np.float32), w))
        self.assertIsNone(Kernel('fused').project(np.zeros((3, 64), np.float32), w))

    def test_cache(self):
        c = e.cargar()
        mem = e.codificar([3, 12, 34])
        dec = Decoder(e, mem, 4)
        for ids in ([1], [1, 6], [1, 6, 17], [1], [1, 9]):
            np.testing.assert_allclose(dec.step(ids), e.decodificar(mem, ids), atol=1e-4, rtol=0)
        with self.assertRaises(ValueError):
            dec.step([1, 9, 3, 4])


if __name__ == '__main__':
    unittest.main()
