"""Validate paired output, report latency percentiles and aggregate rates."""
import os
import json
import sys
import numpy as np


def rows(name):
    with open(name, encoding='utf8') as stream:
        return list(map(json.loads, stream))


for name in sys.argv[1:]:
    runs = [r for r in rows(name) if r['rep'] >= 0]
    assert len(set(tuple(r['ids']) for r in runs)) == 1
    ids = runs[0]['ids']
    assert ids[-1] == 2
    n = len(ids)-1
    print(name, n, 'visible tokens')
    for mode in ('fused', 'native'):
        group = [r for r in runs if r['mode']==mode]
        assert sorted(r['rep'] for r in group) == list(range(12))
        times = np.array([[r[k] for k in ('ms','ttft','tpot')] for r in group])
        print(mode, 'p50/p95 ms [total TTFT TPOT]', np.percentile(times,[50,95],axis=0))
        samples = np.random.default_rng(42).choice(times[:,2],(10000,len(group)))
        print('decode',1000/times[:,2].mean(),'95% bootstrap',
              np.percentile(1000/samples.mean(axis=1),[2.5,97.5]))
        print('end-to-end',1000*n/times[:,0].mean(),
              'runs >=100',int((times[:,0]<=10*n).sum()))

quality = rows(os.environ.get('QUALITY_FILE', 'results/quality-native.jsonl'))
for mode in ('numpy','native'):
    group = [r for r in quality if r['mode']==mode]
    assert len(group)==8 and all(all(r['match']) for r in group)
    ppl = np.exp(sum(r['nll'] for r in group)/sum(r['tokens'] for r in group))
    error = max(r['maximum'] for r in group)
    print(mode,'PPL',ppl,'max error',error)
    if mode == 'numpy':
        base = ppl
    assert error <= .001 and ppl <= base*1.001
