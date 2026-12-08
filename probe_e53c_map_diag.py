# -*- coding: utf-8 -*-
"""诊断：审计表的 grid 列为什么对不上 seg_verses（E-53b 映射命中率仅 2.4%）。"""
import collections
import os
import sys

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import build_lhm_teng3 as PROD
grid_spans = PROD.grid_spans
VERSE_LEN = PROD.VERSE_LEN

z = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz"))
row2v = z["row2v"]
rowmeta = z["rowmeta"]
rowidx = {}
for ri in range(len(rowmeta)):
    rowidx[(int(rowmeta[ri][0]), int(rowmeta[ri][1]))] = ri

sz = np.load(os.path.join(BASE, "work", "lhm_align_page", "split_map.npz"))
seg_verses = collections.defaultdict(list)
for k in range(len(sz["spl_ri"])):
    ri = int(sz["spl_ri"][k])
    seg_verses[ri].append((int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
                            int(sz["spl_v"][k])))
for ri in seg_verses:
    seg_verses[ri].sort()

print("rowidx 键样例: %s" % list(rowidx)[:3])
print("seg_verses 键样例: %s" % list(seg_verses)[:3])

n = 0
path = os.path.join(BASE, "work", "teng3_full_audit2.tsv")
with open(path, encoding="utf-8", errors="replace") as f:
    f.readline()
    for ln in f:
        q = ln.rstrip("\n").split("\t")
        if len(q) < 9:
            continue
        roles = q[7].split("|")
        if "grid" not in roles:
            continue
        L = int(q[4]); nseg = int(q[5])
        page, line, col = int(q[1]), int(q[2]), int(q[3])
        segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
        ri = rowidx.get((page, line))
        sv = seg_verses.get(ri) if ri is not None else None
        print("file=%s page=%d line=%d col=%d L=%d nseg=%d"
              % (q[0][:16], page, line, col, L, nseg))
        print("   grid_spans=%s" % (segs,))
        print("   ri=%s rowmeta=%s row2v=%s"
              % (ri, rowmeta[ri] if ri is not None else None,
                 row2v[ri] if ri is not None else None))
        print("   sv=%s  len(sv)=%s  len(segs)=%s  段数匹配=%s"
              % (sv, len(sv) if sv else 0, len(segs),
                 (sv is not None and len(sv) == len(segs))))
        n += 1
        if n >= 6:
            break
