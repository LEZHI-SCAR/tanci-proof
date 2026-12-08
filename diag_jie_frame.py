# -*- coding: utf-8 -*-
"""探测：版框边界 vs 版心栏位置。"""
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

# 竖直框线：整列墨量接近满高
colink = (g < INK).sum(axis=0)
print("page", W, H)
for x in range(W):
    if colink[x] > H * 0.5:
        print("vline x=%d  ink=%d (%.2f H)" % (x, colink[x], colink[x] / float(H)))

print("--- find_frame ---")
print(MP.find_frame(g))
