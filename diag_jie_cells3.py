# -*- coding: utf-8 -*-
"""探测：各栏切字格高分布，用于识别版心小字栏。"""
import os, sys, json
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jie_grid as JG
import ocr_tyh_jie_mp as MP

png = sys.argv[1] if len(sys.argv) > 1 else "books/tianyuhua_jie/img/s100/p00005.png"
g = np.array(Image.open(png).convert("L"))
H, W = g.shape
print("page size", W, H)

INK = JG.INK

top, bottom, left, right = MP.find_frame(g)
print("frame", top, bottom, left, right)
cols = MP.find_columns(g, (top, bottom, left, right))
print("cols", len(cols))
for x0, x1, _ in cols:
    strip = g[top:bottom + 1, x0:x1]
    s = strip[29:-24, :] if strip.shape[0] > 80 else strip
    cells = JG.split_cells(s)
    hs = [b - a for a, b in cells]
    if hs:
        print("x=%-6d n=%-3d cellh med=%-6d min=%-5d max=%-5d  %s"
              % ((x0 + x1) // 2, len(cells), int(np.median(hs)), min(hs), max(hs),
                 [int(h) for h in hs[:6]]))
    else:
        print("x=%-6d n=0" % ((x0 + x1) // 2))
