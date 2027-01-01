"""Optional local experiments for IA_A. Lonk 1 (c) juniorguardia83-cloud."""
import ctypes as ct
from pathlib import Path
import numpy as np


class Kernel:
    def __init__(self, mode):
        if mode not in ('fused', 'int8'):
            raise ValueError(mode)
        self.lib = lib = ct.CDLL(str(Path(__file__).resolve().with_name("_lonk_w8.so")))
        self.isa = lib.lonk_isa()
        self.mode = mode
        for fn, pointers, ints in [(lib.lonk_mv, 4, 2), (lib.lonk_quant, 3, 2),
                                   (lib.lonk_mm, 6, 4)]:
            fn.argtypes = [ct.c_void_p]*pointers + [ct.c_int]*ints
            fn.restype = ct.c_int if fn == lib.lonk_quant else None

    def project(self, x, w, prepared=None):
        if not w._supported() or x.dtype != np.float32 or x.ndim not in (1, 2):
            return None
        n, k = w.shape
        m = 1 if x.ndim == 1 else x.shape[0]
        if (not self.isa or x.shape[-1] != k or k % 64 or k > 1536 or n > 5636 or not 0 < m <= 90
                or (m > 1 and self.mode == 'fused')):
            return None
        source = x
        x = np.require(x, requirements=['C', 'A'])
        out = np.empty((*x.shape[:-1], n), np.float32)
        q, s, dst = w._q.ctypes.data, w._s.ctypes.data, out.ctypes.data
        if self.mode == 'fused':
            self.lib.lonk_mv(x.ctypes.data, q, s, dst, n, k)
            return out
        # Only share activations inside projections of the very same input.
        if prepared is not None and prepared:
            previous, a, sx = prepared
            if previous is not source:
                raise ValueError("Activation reuse requires identical input")
        else:
            a, sx = np.empty_like(x, dtype=np.int8), np.empty(m, np.float32)
            if not self.lib.lonk_quant(x.ctypes.data, a.ctypes.data, sx.ctypes.data, m, k):
                return None
            if prepared is not None:
                prepared.extend((source, a, sx))
        correction = None
        if self.isa == 4:
            if not hasattr(w, '_offset'):
                w._offset = w._q.sum(axis=1, dtype=np.int32) * 128
            correction = w._offset.ctypes.data
        self.lib.lonk_mm(a.ctypes.data, q, sx.ctypes.data, s, correction,
                         dst, m, n, k, self.isa)
        return out


class Decoder:
    """One encoder result per prompt. Self-attention state belongs to one candidate."""
    def __init__(self, engine, mem, capacity, incremental=True, prealloc=True):
        self.e, self.mem = engine, mem
        c = engine.cargar()
        self.p, self.cf = c['P'], c['cfg']
        self.incremental = incremental
        self.cross = {}
        prepared = []
        for i in range(self.cf['capas']):
            name = f'dec.{i}.ca'
            self.cross[name] = engine._lin(self.p, name+'.kv', mem, prepared)
        if incremental:
            self.tables = engine._rope_tab(capacity, self.cf['d']//self.cf['h'])
            self.capacity = capacity
            self.cache = None
            if prealloc:
                self.cache = np.empty((self.cf['capas'], 2, self.cf['kv_h'], capacity,
                                       self.cf['d']//self.cf['h']), np.float32)

    def step(self, ids):
        e, p, cf = self.e, self.p, self.cf
        if not self.incremental:
            return e.decodificar(self.mem, ids, self.cross)
        pos = len(ids)-1
        if pos == 0:
            self.length = 0
            if self.cache is None:
                self.history = [None]*cf['capas']
        if pos != self.length or pos >= self.capacity:
            raise ValueError("Prefijo fuera de secuencia")
        h, kv, d = cf['h'], cf['kv_h'], cf['d']//cf['h']
        cos, sin = (tab[pos:pos+1] for tab in self.tables)
        x = p['ea.weight'][ids[-1:]]
        for i in range(cf['capas']):
            name = f'dec.{i}'
            sa = name+'.sa'
            y = e._rms(p, name+'.n1', x)
            prepared = []
            q = e._lin(p, sa+'.q', y, prepared).reshape(h, 1, d)
            q = e._rope(q, cos, sin)
            k, v = e._lin(p, sa+'.kv', y, prepared).reshape(2, kv, 1, d)
            k = e._rope(k, cos, sin)
            if self.cache is None:
                if pos:
                    k, v = (np.concatenate((old, new), axis=1)
                            for old, new in zip(self.history[i], (k, v)))
                self.history[i] = k, v
            else:
                self.cache[i, 0, :, pos:pos+1] = k
                self.cache[i, 1, :, pos:pos+1] = v
                k, v = self.cache[i, :, :, :pos+1]
            # Keep grouped heads, without duplicating history for GQA.
            z = q.reshape(kv, h//kv, d) @ k.transpose(0, 2, 1) / (d**0.5)
            z = np.exp(z - z.max(-1, keepdims=True))
            z /= z.sum(-1, keepdims=True)
            x = x + e._lin(p, sa+'.o', (z @ v).reshape(1, h*d))
            ca = name+'.ca'
            x = x + e._att(p, ca, e._rms(p, name+'.n2', x), self.mem, cf,
                           cos, sin, rope=False, projected=self.cross[ca])
            x = x + e._ff(p, name+'.ff', e._rms(p, name+'.n3', x))
        self.length += 1
        return e._project(e._rms(p, 'na', x)[-1], p['ea.weight'])


class NativeDecoder(Decoder):
    """Same prefill as Decoder, native single-token layers and contiguous KV."""
    def __init__(self, engine, mem, capacity):
        lib = engine._kernel.lib
        self.layer = lib.lonk_layer_v1
        self.layer.argtypes = [ct.c_void_p]*5 + [ct.c_int]*2
        self.layer.restype = None
        self.head = lib.lonk_dot_v1
        self.head.argtypes = lib.lonk_mv.argtypes
        self.head.restype = None
        super().__init__(engine, mem, capacity, prealloc=False)
        self.keep = []
        self.layers = []
        self.length = 0
        if (self.cf['d'], self.cf['h'], self.cf['kv_h'], self.cf['capas']) != (576,8,4,11):
            raise ValueError("Unsupported decoder")
        if not 0 < capacity <= 64 or not 0 < len(mem) <= 64:
            raise ValueError("Unsupported length")
        self.cache = np.empty((11, capacity, 576), np.float32)

        def ptr(array, shape, dtype=np.float32):
            if (array.shape != shape or array.dtype != dtype or
                    not array.flags.c_contiguous or not array.flags.aligned):
                raise ValueError("Unexpected tensor layout")
            self.keep.append(array)
            return array.ctypes.data

        def weight(name, n, k):
            w = self.p[name+'.weight']
            if not isinstance(w, engine.Wq8):
                raise ValueError("INT8 weights required")
            return [ptr(w._q, (n,k), np.int8), ptr(w._s, (n,))]

        self.embedding = weight('ea', 5636, 576)
        self.rope = [ptr(t, (capacity, 36)) for t in self.tables]
        for i in range(11):
            prefix = f'dec.{i}.'
            args = [ptr(self.p[prefix+f'n{j}.weight'], (576,)) for j in (1,2,3)]
            for name in ('sa.q','sa.kv','sa.o','ca.q','ca.o','ff.gate','ff.up','ff.down'):
                n = 1536 if name in ('ff.gate','ff.up') else 576
                k = 1536 if name == 'ff.down' else 576
                args.extend(weight(prefix+name, n, k))
                args.append(ptr(self.p[prefix+name+'.bias'], (n,)))
            args.append(ptr(self.cross[prefix+'ca'], (len(mem),576)))
            self.layers.append(((ct.c_void_p*28)(*args), self.cache[i].ctypes.data))

    def step(self, ids):
        pos = len(ids)-1
        if not 0 <= pos < self.capacity or (pos and pos != self.length):
            raise ValueError("Non-sequential prefix")
        token = ids[-1]
        if not isinstance(token, (int, np.integer)) or not 0 <= token < 5636:
            raise ValueError("Invalid token")
        x = self.p["ea.weight"][[int(token)]]
        xp = x.ctypes.data
        cos, sin = (p + pos*36*4 for p in self.rope)
        for args, cache in self.layers:
            self.layer(args, xp, cache, cos, sin, pos, len(self.mem))
        self.length = pos+1
        y = self.e._rms(self.p, 'na', x)
        out = np.empty(5636, np.float32)
        self.head(y.ctypes.data, *self.embedding, out.ctypes.data, 5636, 576)
        return out
