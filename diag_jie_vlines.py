# -*- coding: utf-8 -*-
"""探测：左右竖直框线候选（按列墨量占页高比例）。"""
import os, sys
import numpy as np
from PIL import Image

png = sys.argv[1] if len(sys.argv) > 1 else "books/tianyuhua_jie/img/s100/p00005.png"
a = np.array(Image.open(png).convert("L"))
H, W = a.shape
colink = (a < 200).sum(axis=0)
print("page", W, H)
for x in range(0, W):
    r = colink[x] / float(H)
    if r > 0.25:
        print("x=%-5d ink=%-6d ratio=%.3f" % (x, colink[x], r))
