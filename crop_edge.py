# -*- coding: utf-8 -*-
"""裁出左侧边缘，确认版心栏内容。"""
import os, sys
import numpy as np
from PIL import Image

png = sys.argv[1] if len(sys.argv) > 1 else "books/tianyuhua_jie/img/s100/p00005.png"
out = sys.argv[2] if len(sys.argv) > 2 else "work/tyh_left_edge.png"
im = Image.open(png).convert("L")
W, H = im.size
a = np.array(im)
# 左边 x 0..320，全高缩放
crop = a[700:4400, 0:340]
im2 = Image.fromarray(crop).resize((340 // 2, (4400 - 700) // 2))
im2.save(out)
print("saved", out, im2.size)
