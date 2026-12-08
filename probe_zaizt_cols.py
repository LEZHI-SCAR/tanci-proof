# -*- coding: utf-8 -*-
"""探测：《再造天》半叶内的栏界竖线。"""
import os, sys
import numpy as np
import fitz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_layout as PL

PDF = r"D:\文稿夹\新书\再造天\版本二·NLC锦章书局石印本（绘图本）\01_再造天_第一冊.pdf"

d = fitz.open(PDF)
pix = d[3].get_pixmap(dpi=400)
a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
g = a[:, :, 0] if a.ndim == 3 else a
m = PL.binarize(g)
top, bottom, left, right = PL.find_frame(m)
print("frame", top, bottom, left, right)

# 半叶
for hx0, hx1 in [(53, 1329), (1335, 2509)]:
    band = m[top:bottom + 1, hx0:hx1 + 1]
    prof = band.sum(axis=0)
    nz = np.where(prof > 0)[0]
    print("half x=[%d,%d] occupied cols %d..%d" % (hx0, hx1, nz[0], nz[-1]))
    # 打印投影，找局部极小
    k = 9
    ps = np.convolve(prof.astype(float), np.ones(k) / k, mode="same")
    mins = []
    for i in range(3, len(ps) - 3):
        if ps[i] == min(ps[i - 3:i + 4]) and ps[i] < ps.mean() * 0.55:
            mins.append((i, int(ps[i])))
    # 合并相邻
    merged = []
    for i, v in mins:
        if merged and i - merged[-1][0] <= 12:
            continue
        merged.append((i, v))
    print("  valleys(%d):" % len(merged), [(hx0 + i, v) for i, v in merged[:30]])
    print("  mean prof", ps.mean())
