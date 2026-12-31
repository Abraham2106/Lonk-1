"""Lonk 1 (c) juniorguardia83-cloud. Run in a fresh single-threaded process."""
import json
import os
import random
import time
import resource
import numpy as np
import IA_A as engine

prompt = "mi amigo quiere aprender a tocar el piano"


def benchmark():
    native = engine._unpack
    if not engine.RAM_BAJO or native is None:
        raise RuntimeError("Se requiere IA_A_RAM=bajo, IA_A_W8=1 y _lonk_w8.so")
    engine.cargar()
    samples = []
    reference = None
    try:
        for iteration in range(14):
            pair = {}
            for mode in (iteration % 2, 1 - iteration % 2):
                engine._unpack = native if mode else None
                engine.Wq8._lruc.clear()
                random.seed(42)
                np.random.seed(42)
                start = time.perf_counter_ns()
                answer = engine.generar(engine.corregir(engine.qtok(prompt)), maxgen=8)
                pair["w8" if mode else "baseline"] = (time.perf_counter_ns() - start) / 1e6
                if reference is None:
                    reference = answer
                if reference != answer:
                    raise AssertionError("Cambió la respuesta o su confianza")
            print(json.dumps(dict(iteration=iteration, **pair)), flush=True)
            if iteration >= 2:
                samples.append([pair["baseline"], pair["w8"]])
    finally:
        engine._unpack = native
    values = np.array(samples)
    rng = np.random.default_rng(83)
    med = np.median(values[rng.integers(len(values), size=(10000, len(values)))], axis=1)
    print(json.dumps(dict(p50_ms=np.median(values, axis=0).tolist(),
                          p95_ms=np.percentile(values, 95, axis=0).tolist(),
                          sd_ms=values.std(axis=0, ddof=1).tolist(),
                          ratio=np.median(values[:, 0])/np.median(values[:, 1]),
                          ci95=np.percentile(med[:, 0]/med[:, 1], [2.5, 97.5]).tolist(),
                          combined_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))



def projections():
    """Cycle three layers, exceeding the two-entry LRU as in the decoder."""
    native = engine._unpack
    if native is None:
        raise RuntimeError("Kernel W8 inactivo")
    with np.load(os.path.join(engine.DIR, "IA_A_int8.npz")) as z:
        names = [f"dec.{i}.ff.gate.weight" for i in range(3)]
        weights = [engine.Wq8(z[n + "|q"], z[n + "|s"]) for n in names]
    try:
        for rows in (1, 4, 11, 32):
            x = np.random.default_rng(42).standard_normal((rows, 576), dtype=np.float32)
            times = []
            for i in range(22):
                pair = [None, None]
                results = [None, None]
                for mode in (i % 2, 1 - i % 2):
                    engine._unpack = native if mode else None
                    start = time.perf_counter_ns()
                    results[mode] = [engine._project(x, w) for w in weights]
                    pair[mode] = (time.perf_counter_ns() - start) / 3e6
                np.testing.assert_array_equal(*results)
                if i >= 2:
                    times.append(pair)
            med = np.median(times, axis=0)
            print(json.dumps(dict(rows=rows, p50_ms=med.tolist(),
                                  ratio=med[0]/med[1], samples_ms=times)))
    finally:
        engine._unpack = native


if __name__ == "__main__":
    benchmark()
    projections()
