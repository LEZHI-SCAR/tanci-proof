# -*- coding: utf-8 -*-
"""探测：栏内墨迹的纵向分布，用于剔除版心栏。"""
import os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jie_grid as JG
import ocr_tyh_jie_mp as MP

png = sys.argv[1] if len(sys.argv) > 1 else "books/tianyuhua_jie/img/s100/p00005.png"
g = np.array(Image.open(png).convert("L"))
H, W = g.shape
INK = JG.INK
top, bottom, left, right = MP.find_frame(g)
cols = MP.find_columns(g, (top, bottom, left, right))
print("frame", top, bottom, left, right, "cols", len(cols))
for x0, x1, _ in cols:
    strip = g[top:bottom + 1, x0:x1]
    s = strip[29:-24, :] if strip.shape[0] > 80 else strip
    rowink = (s < INK).sum(axis=1)
    nz = np.where(rowink > 0)[0]
    if len(nz) == 0:
        print("x=%-6d empty" % ((x0 + x1) // 2)); continue
    span = nz[-1] - nz[0] + 1
    # 墨迹行数
    nrows = len(nz)
    # 最长连续段
    run = best = 0
    prev = -2
    for v in nz:
        run = run + 1 if v == prev + 1 else 1
        best = max(best, run); prev = v
    print("x=%-6d n=%-3d inkrows=%-5d span=%-5d (%.2f) longest=%-5d (%.2f) top=%d bot=%d"
          % ((x0 + x1) // 2, len(nz), nrows, span, span / float(len(s)),
             best, best / float(len(s)), nz[0], nz[-1]))
    # 打印墨迹行分布（分段）
    segs = []
    a = nz[0]; prev = nz[0]
    for v in nz[1:]:
        if v != prev + 1:
            segs.append((int(a), int(prev)))
            a = v
        prev = v
    segs.append((int(a), int(prev)))
    print("    segs:", segs[:14], "..." if len(segs) > 14 else "")
