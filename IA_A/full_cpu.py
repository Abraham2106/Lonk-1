"""Complete single-candidate generation through EOS, and four-candidate reuse."""
import random
import numpy as np
import IA_A as e
from run_cpu import prompt, setup, emit, now, make
from cpu_lab import Kernel


def main():
    setup('w8')
    unpack = e._unpack
    backends = {'numpy': None, 'w8': None, 'fused': Kernel('fused'), 'int8': Kernel('int8')}
    choose = np.random.choice
    def choice(*args, **kw):
        tok = choose(*args, **kw)
        times.append(now())
        tokens.append(int(tok))
        return tok
    np.random.choice = choice
    try:
        for rep in range(-1, 5):
            order = list(backends)
            for mode in (order if rep % 2 else order[::-1]):
                e._kernel = backends[mode]
                e._unpack = None if mode == 'numpy' else unpack
                e.Wq8._lruc.clear()
                np.random.seed(42)
                random.seed(42)
                times, tokens = [], []
                start = now()
                words = e.corregir(e.qtok(prompt))
                dec = make(words, 'kv' if mode in ('fused', 'int8') else 'none')
                answer = e.generar(words, _decoder=dec)
                elapsed = now()-start
                count = len(tokens)-int(tokens[-1] == 2)
                emit(rep=rep, mode=mode, ms=elapsed, ids=tokens, answer=answer,
                     ttft=times[0]-start, tpot=(times[count-1]-times[0])/max(1, count-1))
        e._kernel, e._unpack = backends['fused'], unpack
        for rep in range(-1, 5):
            for reuse in (bool(rep % 2), not rep % 2):
                np.random.seed(42)
                times, tokens = [], []
                start = now()
                shared = make(words, 'kv') if reuse else None
                answers = [e.generar(words, topk=k, temp=t, _decoder=shared or make(words, 'kv'))
                           for t, k in [(0.35,6), (0.55,8), (0.75,10), (0.95,12)]]
                elapsed = now()-start
                emit(rep=rep, reuse=reuse, ms=elapsed, ids=tokens, answers=answers)
    finally:
        np.random.choice = choose


if __name__ == '__main__':
    main()
