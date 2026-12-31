"""Lonk 1 (c) juniorguardia83-cloud. One process per backend."""
import json
import os
import random
import resource
import sys
import time
import numpy as np
import IA_A as e
from cpu_lab import Kernel, Decoder

prompt = "mi amigo quiere aprender a tocar el piano"
now = lambda: time.perf_counter_ns()/1e6


def emit(**row):
    print(json.dumps(row, ensure_ascii=False), flush=True)


def setup(mode):
    if e._fast:
        raise ValueError("Unset IA_A_CPU for ablations")
    if not e.RAM_BAJO or e._unpack is None:
        raise RuntimeError("Build w8.c + cpu.c, IA_A_W8=1 IA_A_RAM=bajo")
    if mode == 'numpy':
        e._unpack = None
    if mode in ('fused', 'int8'):
        e._kernel = Kernel(mode)
        if not e._kernel.isa:
            raise RuntimeError("No accelerated ISA available")
    t = now()
    c = e.cargar()
    emit(mode=mode, isa=e._kernel.isa if e._kernel else 0, load=now()-t,
         peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return c


def encode(words):
    c = e.cargar()
    return e.codificar(c["tq"].codificar(words)[:e.MAXQ] or [3])


def make(words, cache):
    if cache == 'none':
        return None
    return Decoder(e, encode(words), e.MAXGEN, cache != 'cross', cache != 'concat')


def bench(cache, repeats):
    choose = np.random.choice
    def record(*args, **kw):
        token = choose(*args, **kw)
        stamps.append(now())
        ids.append(int(token))
        return token
    np.random.choice = record
    try:
        for i in range(-2, repeats):
            random.seed(42)
            np.random.seed(42)
            stamps, ids = [], []
            start = now()
            words = e.corregir(e.qtok(prompt))
            decoder = make(words, cache)
            answer = e.generar(words, maxgen=8, _decoder=decoder)
            end = now()
            emit(cache=cache, rep=i, ms=end-start, ttft=stamps[0]-start,
                 tpot=(stamps[-1]-stamps[0])/(len(stamps)-1) if len(stamps)>1 else None,
                 ids=ids, answer=answer, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finally:
        np.random.choice = choose


if __name__ == '__main__':
    mode = sys.argv[1]
    setup(mode)
    for cache in sys.argv[2:]:
        bench(cache, 10)
