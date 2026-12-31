"""Lonk 1 (c) juniorguardia83-cloud."""
import unittest
from unittest.mock import patch
import numpy as np
import IA_A as engine


class TestW8(unittest.TestCase):
    def test_fallback(self):
        with patch.object(engine, "_unpack", None):
            w = engine.Wq8(np.eye(3, dtype=np.int8), np.ones(3, np.float32))
            x = np.ones(3, np.float32)
            np.testing.assert_array_equal(engine._project(x, w), x)

    @unittest.skipIf(engine._unpack is None, "Compilar w8.c y activar IA_A_W8=1")
    def test_panels(self):
        rng = np.random.default_rng(83)
        q = rng.integers(-128, 128, (391, 577), dtype=np.int8)
        s = rng.random(len(q), dtype=np.float32)
        w = engine.Wq8(q, s)
        ref = np.asarray(w)
        for ids in ([], [0, 390, 0], [-1]):
            np.testing.assert_array_equal(w[ids], ref[ids])
        for shape in [(577,), (1, 577), (2, 577), (8, 577), (32, 577)]:
            x = rng.standard_normal(shape, dtype=np.float32)
            np.testing.assert_array_equal(engine._project(x, w), x @ ref.T)
        for other in [engine.Wq8(q, np.array(0.5, np.float32)),
                      engine.Wq8(q[::-1], s)]:
            with patch.object(engine, "_unpack", side_effect=AssertionError):
                np.testing.assert_array_equal(engine._project(x, other), x @ other.T)

    @unittest.skipUnless(engine.RAM_BAJO and engine._unpack, "Se requiere W8 en RAM baja")
    def test_real_logits(self):
        c = engine.cargar()
        for phrase in ("mi amigo quiere aprender a tocar el piano", "¡¡¡ 𐍈 ??? 123 ñ"):
            ids = c["tq"].codificar(engine.corregir(engine.qtok(phrase)))[:engine.MAXQ] or [3]
            with patch.object(engine, "_unpack", None):
                ref = engine.codificar(ids)
            mem = engine.codificar(ids)
            np.testing.assert_array_equal(mem, ref)
            prefix = [1]
            for _ in range(8):
                with patch.object(engine, "_unpack", None):
                    expected = engine.decodificar(ref, prefix)
                actual = engine.decodificar(mem, prefix)
                np.testing.assert_array_equal(actual, expected)
                prefix.append(int(actual.argmax()))


if __name__ == "__main__":
    unittest.main()
