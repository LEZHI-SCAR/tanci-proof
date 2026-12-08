"""字形库构建与判别（网格密度特征版）。"""
import os, sys, json, time, pickle, re
from collections import defaultdict
import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from glyph_engine2 import GlyphEngineV2

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN_RE = re.compile(r"[\u3400-\u9fff]")
LIB = os.path.join(BASE, "glyph_lib.pkl")
MAX_PER_CHAR = 8


def feat_dist(a, b):
    """特征余弦距离（特征已 L2 归一化时可用点积）。"""
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(a @ b) / (na * nb)


def build_library(pages, out=LIB, max_per_char=MAX_PER_CHAR):
    eg = GlyphEngineV2()
    lib = defaultdict(list)
    t0 = time.time()
    for p in pages:
        try:
            gl = eg.page_glyphs(p)
        except Exception as e:
            print("ERR", p, e, flush=True)
            continue
        for ch, g, sc in gl:
            if g is None or not HAN_RE.match(ch):
                continue
            lst = lib[ch]
            if len(lst) < max_per_char:
                lst.append(g.astype(np.float32))
        if p % 200 == 0:
            print(f"  p{p} chars={len(lib)} {time.time()-t0:.0f}s", flush=True)
    lib = {k: np.array(v, dtype=np.float32) for k, v in lib.items()}
    with open(out, "wb") as f:
        pickle.dump(lib, f)
    print("saved", out, "chars:", len(lib), "%.0fs" % (time.time() - t0))
    return lib


class GlyphJudge:
    def __init__(self, lib_path=None):
        self.lib = pickle.load(open(lib_path or LIB, "rb"))
        keys = list(self.lib.keys())
        self.keys = keys
        mats, owner = [], []
        for k in keys:
            M = self.lib[k]
            for row in M:
                mats.append(row)
                owner.append(k)
        self.M = np.array(mats, dtype=np.float32)
        self.Mn = self.M / (np.linalg.norm(self.M, axis=1, keepdims=True) + 1e-9)
        self.own = np.array(owner)
        self.idx_of = {}
        for i, k in enumerate(owner):
            self.idx_of.setdefault(k, []).append(i)

    def nn(self, g, exclude=None, topn=4):
        v = g / (np.linalg.norm(g) + 1e-9)
        sim = self.Mn @ v
        dist = 1.0 - sim
        if exclude is not None:
            mask = self.own == exclude
            dist = dist.copy()
            dist[mask] = 1e9
        k = min(topn, len(dist) - 1)
        idx = np.argpartition(dist, k)[:k]
        idx = idx[np.argsort(dist[idx])]
        return [(self.own[i], float(dist[i])) for i in idx]

    def d_self(self, ch, g):
        ids = self.idx_of.get(ch)
        if not ids or len(ids) < 2:
            return 1.0
        best = 1e9
        for i in ids:
            d = feat_dist(g, self.M[i])
            if d < best:
                best = d
        return best

    def judge_page(self, page_no, margin=0.0):
        eg = GlyphEngineV2()
        out = []
        for ch, g, sc in eg.page_glyphs(page_no):
            if g is None or not HAN_RE.match(ch):
                continue
            cands = self.nn(g, exclude=ch, topn=3)
            if not cands:
                continue
            ds = self.d_self(ch, g)
            do, oc = cands[0][1], cands[0][0]
            if do < ds - margin:
                out.append((page_no, ch, oc, ds, do))
        return out


if __name__ == "__main__":
    a = int(sys.argv[1]); b = int(sys.argv[2])
    build_library(range(a, b + 1))
