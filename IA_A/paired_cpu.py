"""Interleave the unmodified git baselines with the opt-in candidate."""
import random
import subprocess
import types
import numpy as np
import IA_A as current
from run_cpu import now, emit, prompt


def original(rev):
    src = subprocess.check_output(['git', 'show', rev+':IA_A/IA_A.py'])
    mod = types.ModuleType('baseline')
    mod.__file__ = current.__file__
    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    mod.cargar()
    return mod


def main():
    assert current._fast and current.RAM_BAJO
    engines = {
        'numpy': original('b5d7debf84b66e0d688de8227e6193733a880767'),
        'w8': original('e2a558ecb6d4c5afd8cbcb943124f6c2eef180b2'),
        'fused': current,
    }
    current.cargar()
    emit(order=list(engines))
    choose = np.random.choice
    def record(*args, **kwargs):
        token = choose(*args, **kwargs)
        stamps.append(now())
        ids.append(int(token))
        return token
    np.random.choice = record
    try:
        for rep in range(-2, 12):
            order = list(engines)
            j = rep % 3
            order = order[j:]+order[:j]
            for mode in (order if rep % 2 else order[::-1]):
                e = engines[mode]
                np.random.seed(42)
                random.seed(42)
                stamps, ids = [], []
                start = now()
                answer = e.generar(e.corregir(e.qtok(prompt)), maxgen=8)
                elapsed = now()-start
                emit(mode=mode, rep=rep, ms=elapsed, ids=ids, answer=answer,
                     ttft=stamps[0]-start, tpot=(stamps[-1]-stamps[0])/(len(ids)-1))
    finally:
        np.random.choice = choose


if __name__ == '__main__':
    main()
