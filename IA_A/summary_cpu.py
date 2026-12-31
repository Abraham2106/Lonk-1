import sys
import json
from pathlib import Path
import numpy as np

rng = np.random.default_rng(84)


def read(name):
    file = Path(sys.argv[1] if len(sys.argv) > 1 else 'results')/(name+'.jsonl')
    if not file.exists():
        return []
    return [r for r in map(json.loads, file.open()) if r.get('rep', 0) >= 0]


def groups(rows, *keys):
    out = {}
    for row in rows:
        key = tuple(row.get(k) for k in keys)
        out.setdefault(key, []).append(row)
    return out.items()


def stats(rows):
    t = np.array([r['ms'] for r in rows])
    b = np.median(rng.choice(t, (10000,len(t))), axis=1)
    med = lambda k: np.median([r[k] for r in rows])
    print(len(t), np.round([np.median(t),np.percentile(t,95), t.std(), *np.percentile(b,[2.5,97.5])],2),
          np.round([med('ttft'),med('tpot'),1000/med('tpot')],2) if 'ttft' in rows[0] else '',
          len({tuple(r['ids']) for r in rows}),len(rows[0]['ids']))


for mode in ('numpy','w8','fused','int8'):
    rows = read(mode)
    if rows:
        print(mode, round(max(r['peak'] for r in rows)/1024, 2))
    for key, data in groups(rows[1:], 'cache'):
        print(key, end=' ')
        stats(data)
for key, data in groups(read('quality'), 'mode','kv'):
    ppl = np.exp(sum(r['nll'] for r in data)/sum(r['tokens'] for r in data))
    print(key,len(data),sum(r['tokens'] for r in data),ppl,max(r['maximum'] for r in data),
          np.sum([r['match'] for r in data],axis=0),sum(r['top_change'] for r in data))
for key, data in groups(read('profile')[1:], 'op', 'mode', 'rows'):
    print(key, end=' ')
    fields = {'forward':['enc','prefix8','cross'], 'prepare':['quant','offset','pack'],
              'gate':['ms','max_abs','rel_l2']}[key[0]]
    for f in fields:
        print(f,round(np.median([r[f] for r in data]),7),end=' ')
    if key[0]=='forward':
        print('step8', round(np.median([r['steps'][-1] for r in data]),3),end='')
    print()
for name in ('full','paired'):
    for key, data in groups(read(name)[1:], 'mode','reuse','cache'):
        print(key,end=' ')
        stats(data)

for name in ('paired', 'full'):
    rows = [r for r in read(name) if r.get('rep',-1)>=0 and 'mode' in r]
    if not rows:
        continue
    assert len({tuple(r['ids']) for r in rows}) == 1
    series = {mode: np.array([r['ms'] for r in rows if r['mode']==mode])
              for mode in ('numpy','w8','fused')}
    index = np.random.default_rng(42).integers(len(series['numpy']),size=(10000,len(series['numpy'])))
    for mode in ('numpy', 'w8'):
        base, fast = series[mode], series['fused']
        ratio = np.median(base[index],axis=1)/np.median(fast[index],axis=1)
        print(name,mode,'/ fused',np.median(base)/np.median(fast),np.percentile(ratio,[2.5,97.5]))

quality = read('quality')
reference = [r for r in quality if r['mode']=='numpy']
def perplexity(rows):
    return np.exp(sum(r['nll'] for r in rows)/sum(r['tokens'] for r in rows))

assert len(reference) == 8
for key, data in groups(quality, 'mode', 'kv'):
    passed = (len(data) == len(reference)
              and all(all(r['match']) and r['maximum'] <= .001 for r in data)
              and perplexity(data) <= 1.001*perplexity(reference))
    print(key, 'PASS' if passed else 'REJECT')
    if key == ('fused', True) and not passed:
        raise SystemExit("Fused KV failed quality checks")
