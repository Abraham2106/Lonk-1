"""Isolated forward passes and kernel diagnostics. Single-threaded only."""
import numpy as np
import IA_A as e
from run_cpu import emit, now, setup, prompt, encode
from cpu_lab import Kernel, Decoder


def time_call(fn):
    t = now()
    val = fn()
    return now()-t, val


def profile():
    c = setup('w8')
    unpack = e._unpack
    modes = {'numpy': None, 'w8': None, 'fused': Kernel('fused'), 'int8': Kernel('int8')}
    weights = [c['P'][f'dec.{i}.ff.gate.weight'] for i in range(3)]
    rng = np.random.default_rng(42)
    words = e.corregir(e.qtok(prompt))
    for m in (1, 4, 11, 32):
        x = rng.standard_normal((m, 576), dtype=np.float32)
        refs = [x @ np.asarray(w).T for w in weights]
        for mode, kernel in modes.items():
            e._kernel = kernel
            e._unpack = None if mode == 'numpy' else unpack
            e.Wq8._lruc.clear()
            for rep in range(-2, 20):
                elapsed, outputs = time_call(lambda: [e._project(x, w) for w in weights])
                diff = np.array(outputs)-refs
                emit(op='gate', mode=mode, rows=m, rep=rep, ms=elapsed/3,
                     max_abs=float(abs(diff).max()), rel_l2=float(np.linalg.norm(diff)/np.linalg.norm(refs)))
        w = weights[0]
        a, scales = np.empty_like(x, np.int8), np.empty(m, np.float32)
        for rep in range(-2, 20):
            t, ok = time_call(lambda: kernel.lib.lonk_quant(x.ctypes.data, a.ctypes.data,
                              scales.ctypes.data, m, x.shape[1]))
            assert ok
            offset, _ = time_call(lambda: w._q.sum(axis=1, dtype=np.int32)*128)
            # Measure a proposed contiguous 2x8 pack separately, without caching it.
            pack, _ = time_call(lambda: w._q.reshape(-1, 2, 72, 8).transpose(0, 2, 1, 3).copy())
            emit(op='prepare', rows=m, rep=rep, quant=t, offset=offset, pack=pack)
    for mode, kernel in modes.items():
        e._kernel = kernel
        e._unpack = None if mode == 'numpy' else unpack
        e.Wq8._lruc.clear()
        ids = [1, 744, 930, 2836, 2787, 331, 94, 6]
        for rep in range(-2, 8):
            enc, mem = time_call(lambda: encode(words))
            full, ref = time_call(lambda: e.decodificar(mem, ids))
            cross, dec = time_call(lambda: Decoder(e, mem, e.MAXGEN))
            times = []
            for pos in range(1, len(ids)+1):
                t, logits = time_call(lambda: dec.step(ids[:pos]))
                times.append(t)
            emit(op='forward', mode=mode, rep=rep, enc=enc, prefix8=full,
                 cross=cross, steps=times, diff=float(np.max(abs(logits-ref))))


if __name__ == '__main__':
    profile()
