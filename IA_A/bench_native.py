"""Interleaved single-stream decoding with the original sampler and EOS."""
import os
import random
import time
import json
import resource
from unittest.mock import patch
import numpy as np
import IA_A as e
from cpu_lab import NativeDecoder
from run_cpu import prompt

clock = time.perf_counter_ns


def trial(mode, rep):
    os.environ['IA_A_CPU'] = mode
    random.seed(42)
    np.random.seed(42)
    ids, stamps = [], []
    choose = np.random.choice

    def record(*args, **kwargs):
        token = choose(*args, **kwargs)
        stamps.append(clock())
        ids.append(int(token))
        return token

    with patch.object(np.random, 'choice', record):
        start = clock()
        words = e.corregir(e.qtok(prompt))
        decoder = e._new_decoder(words, e.MAXGEN)
        ready = clock()
        assert isinstance(decoder, NativeDecoder) == (mode == 'native')
        answer = e.generar(words, _decoder=decoder)
        elapsed = (clock()-start)/1e6
    visible = len(ids)-int(ids[-1] == 2)
    assert visible > 1
    return dict(mode=mode, rep=rep, ids=ids, text=answer[0], ms=elapsed,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                prefill=(ready-start)/1e6, ttft=(stamps[0]-start)/1e6,
                tpot=(stamps[visible-1]-stamps[0])/1e6/(visible-1),
                e2e_tps=visible*1000/elapsed,
                selection_ms=[(t-start)/1e6 for t in stamps])


if __name__ == '__main__':
    assert e._fast
    e.cargar()
    expected = None
    for rep in range(-2, 12):
        for mode in (('fused','native') if rep % 2 else ('native','fused')):
            row = trial(mode, rep)
            print(json.dumps(row), flush=True)
            if expected is None:
                expected = row['ids']
            assert row['ids'] == expected
