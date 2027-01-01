"""Paired logits and text comparison on independent Spanish examples."""
import json
import sys
import numpy as np
import IA_A as e
from cpu_lab import Decoder, Kernel, NativeDecoder
from run_cpu import encode, emit


def evaluate(native=False):
    c = e.cargar()
    unpack = e._unpack
    assert unpack and e.RAM_BAJO and not e._fast
    with open("eval_pairs.json", encoding="utf8") as f:
        pairs = json.load(f)
    engines = {'numpy': None, 'w8': None, 'fused': Kernel('fused'), 'int8': Kernel('int8')}
    assert engines['int8'].isa
    cases = [('numpy', False), ('w8', False), ('fused', False), ('int8', False),
             ('w8', True), ('fused', True), ('int8', True)]
    if native:
        engines['native'] = engines['fused']
        cases = [('numpy', False), ('native', True)]
    for index, (question, target) in enumerate(pairs):
        words = e.corregir(e.qtok(question))
        labels = c['ta'].codificar(e.qtok(target)) + [2]
        for mode, cache in cases:
            e._unpack = None if mode == 'numpy' else unpack
            e._kernel = engines[mode]
            mem = encode(words)
            cls = NativeDecoder if mode == "native" else Decoder
            dec = cls(e, mem, e.MAXGEN) if cache else None
            prefix, logits = [1], []
            for tok in labels:
                z = dec.step(prefix) if cache else e.decodificar(mem, prefix)
                logits.append(z)
                prefix.append(tok)
            z = np.asarray(logits, np.float64)
            if not np.isfinite(z).all():
                raise ValueError('non-finite logits')
            nll = (np.logaddexp.reduce(z, axis=1)-z[np.arange(len(labels)), labels]).sum()
            answers = []
            for temp in (0, .85):
                np.random.seed(42)
                answers.append(e.generar(words, temp=temp, maxgen=8, _decoder=dec)[0])
            if mode == 'numpy':
                base, expected = z, answers
            diff = np.abs(z-base)
            emit(pair=index, mode=mode, kv=cache, tokens=len(labels), unk=labels.count(3),
                 dict_hit=" ".join(words) in c['dict'], nll=nll, maximum=diff.max(),
                 rel_l2=np.linalg.norm(diff)/np.linalg.norm(base),
                 top_change=int((base.argmax(1)!=z.argmax(1)).sum()),
                 answers=answers, match=[a == b for a, b in zip(answers, expected)])


if __name__ == '__main__':
    evaluate("--native" in sys.argv)
