"""Verify the opt-in path, including reranking and candidate reset."""
import random
import numpy as np
import IA_A as e
from run_cpu import emit, prompt

assert e._fast
words = e.corregir(e.qtok(prompt))
np.random.seed(42)
random.seed(42)
result = e.deliberar(words)
assert result[2] == 4
np.random.seed(42)
candidates = [e.generar(words, topk=k, temp=t) for t,k in
              [(0.35,6), (0.55,8), (0.75,10), (0.95,12)]]
assert result[:2] == max(candidates, key=lambda r: e._puntua(*r, words, ()))
emit(candidates=len(candidates), shared_matches_individual=True, winner=result[:2])
