"""字形判别 —— 用全书字形库找出被误识的字。"""
import os, sys, json, pickle, time, re
from collections import defaultdict
import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from glyph_engine2 import GlyphEngineV2, GSIZE

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN_RE = re.compile(r"[\u3400-\u9fff]")


def shape_dist(a, b):
    av = a.ravel() - a.mean()
    bv = b.ravel() - b.mean()
    dn = np.linalg.norm(av) * np.linalg.norm(bv)
    corr = float(av @ bv / dn) if dn > 0 else 0.0
    l1 = float(np.abs(a - b).mean())
    return 1.0 - corr + 2.0 * l1


class GlyphJudge:
    def __init__(self, lib_path=None):
        self.lib = pickle.load(open(lib_path or os.path.join(BASE, "glyph_lib.pkl"), "rb"))
        # 展平为矩阵，便于快速最近邻
        self.keys = list(self.lib.keys())
        self.mats = []
        self.owner = []
        for k in self.keys:
            for g in self.lib[k]:
                self.mats.append(g.ravel())
                self.owner.append(k)
        self.M = np.array(self.mats, dtype=np.float32)
        self.Mn = self.M - self.M.mean(axis=1, keepdims=True)
        self.norms = np.linalg.norm(self.Mn, axis=1)
        self.own = np.array(self.owner)

    def nn(self, g, exclude=None, topn=3):
        """返回 [(char, dist), ...]"""
        v = g.ravel().astype(np.float32)
        v = v - v.mean()
        nv = np.linalg.norm(v)
        if nv == 0:
            return []
        cos = (self.Mn @ v) / (self.norms * nv + 1e-9)
        l1 = np.abs(self.M - g.ravel()).mean(axis=1)
        dist = 1.0 - cos + 2.0 * l1
        if exclude is not None:
            dist[self.own == exclude] = 1e9
        idx = np.argpartition(dist, min(topn, len(dist) - 1))[:topn]
        idx = idx[np.argsort(dist[idx])]
        return [(self.own[i], float(dist[i])) for i in idx]

    def judge_page(self, page_no):
        """返回 [(page, char, glyph, nearest_char, d_self, d_other)] 可疑项"""
        eg = GlyphEngineV2()
        gl = eg.page_glyphs(page_no)
        out = []
        for ch, g, sc in gl:
            if g is None or not HAN_RE.match(ch):
                continue
            cands = self.nn(g, exclude=ch, topn=3)
            if not cands:
                continue
            best_other, d_other = cands[0]
            # d_self：到同字其它样本
            same = [x for x in self.lib.get(ch, [])]
            d_self = min((shape_dist(g, x) for x in same), default=9.0)
            if len(same) < 2:
                d_self = 9.0
            out.append((page_no, ch, g, best_other, d_self, d_other))
        return out


if __name__ == "__main__":
    j = GlyphJudge()
    print("字形库:", len(j.lib), "字,", len(j.own), "样本")
    t0 = time.time()
    res = []
    for p in [51, 52, 53]:
        res.extend(j.judge_page(p))
    print("耗时 %.1fs" % (time.time() - t0))
    # 排序：d_other 远小于 d_self 的最可疑
    res.sort(key=lambda r: (r[5] - min(r[4], 3.0)))
    print("\n--- 最可疑（其他字明显更接近）---")
    for pg, ch, g, oc, ds, do in res[:25]:
        flag = "★" if do < ds - 0.05 else " "
        print(f" {flag} p{pg} {ch} -> 疑为 {oc}   d_self={ds:.3f} d_other={do:.3f}")
