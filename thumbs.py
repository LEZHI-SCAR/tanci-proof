# -*- coding: utf-8 -*-
"""生成页面缩略图，供目视确认版面结构。"""
import os, sys
from PIL import Image

outdir = sys.argv[1]
os.makedirs(outdir, exist_ok=True)
for png in sys.argv[2:]:
    im = Image.open(png).convert("L")
    W, H = im.size
    # 缩到宽 900
    nw = 900
    nh = int(H * nw / float(W))
    im2 = im.resize((nw, nh))
    name = os.path.splitext(os.path.basename(png))[0] + ".png"
    p = os.path.join(outdir, name)
    im2.save(p)
    print(p, im.size, "->", im2.size)
