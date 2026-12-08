# -*- coding: utf-8 -*-
"""探测：各栏的"每行墨迹宽度中位数"，用于区分版心栏（小字+细界行）与正文栏（整字满行）。"""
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
    print("==", png, "frame", top, bottom, left, right, "cols", len(cols))
    for x0, x1, _ in cols:
        strip = g[top:bottom + 1, x0:x1]
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        rowink = (s < JG.INK).sum(axis=1)
        nz = np.where(rowink > 0)[0]
        if len(nz) == 0:
            continue
        w = rowink[nz]
        print("  x=%-6d w=%-4d  rows_ink=%-5d  wmed=%-6.1f  wmean=%-6.1f  wmax=%-4d  coverage=%.2f"
              % ((x0 + x1) // 2, x1 - x0, len(nz), np.median(w), w.mean(), w.max(),
                 len(nz) / float(len(s))))
