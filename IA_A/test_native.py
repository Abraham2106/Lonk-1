"""Exercise the complete cache, optional kernel and repeated candidates."""
import unittest
from unittest.mock import patch
import numpy as np
import IA_A as e
from cpu_lab import Decoder, NativeDecoder, Kernel


@unittest.skipUnless(e.RAM_BAJO and e._unpack, 'Enable IA_A_RAM=bajo IA_A_W8=1')
class TestNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = Kernel('fused')
            if not cls.kernel.isa or not hasattr(cls.kernel.lib, 'lonk_layer_v1'):
                raise unittest.SkipTest('No native backend')
        except (AttributeError, OSError) as exc:
            raise unittest.SkipTest('Compile decode.c with cpu.c and w8.c') from exc

    def test_sequence(self):
        with patch.object(e, '_kernel', self.kernel):
            mem = e.codificar([3, 6] * 16)
            ref = Decoder(e, mem, 64)
            fast = NativeDecoder(e, mem, 64)
            ids = [1]
            for _ in range(64):
                actual = fast.step(ids)
                expected = ref.step(ids)
                np.testing.assert_allclose(actual, expected, atol=.001, rtol=0)
                self.assertEqual(actual.argmax(), expected.argmax())
                ids.append(int(expected.argmax()))
            with self.assertRaises(ValueError):
                fast.step(ids)
            with self.assertRaises(ValueError):
                fast.step([5636])
            np.testing.assert_allclose(fast.step([1]), ref.step([1]), atol=.001, rtol=0)

    def test_activation(self):
        with patch.object(e, '_kernel', self.kernel), patch.dict('os.environ', IA_A_CPU='native'):
            self.assertIsInstance(e._new_decoder(['hola'], 64), NativeDecoder)
            self.assertIs(type(e._new_decoder(['hola'], 65)), Decoder)


if __name__ == '__main__':
    unittest.main()
