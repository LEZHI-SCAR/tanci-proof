# -*- coding: utf-8 -*-
"""探测：宽行覆盖率（排除细界行），区分版心栏与正文栏。"""
import os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jie_grid as JG
import ocr_tyh_jie_mp as MP

for png in sys.argv[1:]:
    g = np.array(Image.open(png).convert("L"))
    H, W = g.shape
    top, bottom, left, right = MP.find_frame(g)
    cols = MP.find_columns(g, (top, bottom, left, right))
    print("==", os.path.basename(png), "frame", top, bottom, left, right, "cols", len(cols))
    for x0, x1, _ in cols:
        w = x1 - x0
        strip = g[top:bottom + 1, x0:x1]
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        rowink = (s < JG.INK).sum(axis=1)
        thr = max(3, int(w * 0.15))
        wide = np.where(rowink >= thr)[0]
        # 宽行的分段长度
        seglen = []
        if len(wide):
            a = wide[0]; prev = wide[0]
            for v in wide[1:]:
                if v != prev + 1:
                    seglen.append(int(prev - a + 1)); a = v
                prev = v
            seglen.append(int(prev - a + 1))
        medseg = np.median(seglen) if seglen else 0
        print("  x=%-6d w=%-4d wrows=%-5d cov=%.2f  medseg=%-6.0f  nseg=%-4d"
              % ((x0 + x1) // 2, w, len(wide), len(wide) / float(len(s)),
                 medseg, len(seglen)))
