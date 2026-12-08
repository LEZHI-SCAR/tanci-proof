# -*- coding: utf-8 -*-
"""刻本切字效果自检：切出字格 -> 拼成行图 -> 目视/统计验证。"""
import os, sys
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import jie_grid as JG

P = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_jie\img\s100\p00005.png"
OUT = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_jie\probe"

g = np.array(Image.open(P).convert("L"))
H, W = g.shape
ink = g < JG.INK
rows = ink.sum(axis=1)
cols = ink.sum(axis=0)

# 文字区（排除上方/下方的稀疏墨迹：版心款、框线）
nz = np.where(rows > 0)[0]
top, bot = int(nz[0]), int(nz[-1])

# 找竖栏分隔（长竖线 = 栏界）：把连续像素聚成簇，取簇中心
colcnt = ink[top:bot + 1].sum(axis=0)
thr = (bot - top) * 0.5
groups = []
sx = None
for x in range(W):
    if colcnt[x] > thr:
        if sx is None:
            sx = x
    else:
        if sx is not None:
            groups.append((sx + x - 1) // 2)
            sx = None
if sx is not None:
    groups.append((sx + W - 1) // 2)
print("长竖线簇中心 x:", groups)

# 去掉右侧框线（最外的一根通常是版框右界）
if len(groups) >= 3:
    x0, x1 = groups[-3], groups[-2]
else:
    x0, x1 = 200, 460
strip = g[top:bot + 1, x0:x1]
print("栏 x=%d..%d  宽=%d  高=%d" % (x0, x1, x1 - x0, strip.shape[0]))

# 去掉上下框线
if strip.shape[0] > 200:
    s = strip[40:-40, :]
else:
    s = strip
print("去框线后高:", s.shape[0])

prof = JG._profile(s)
p0 = JG.est_pitch_fft(prof)
print("FFT pitch = %s" % (("%.1f" % p0) if p0 else None))

cells = JG.split_cells(s)
print("切出 %d 格" % len(cells))
if cells:
    hs = [b - a for a, b in cells]
    print("格高分布: min=%d max=%d 均=%.0f" % (min(hs), max(hs), sum(hs) / len(hs)))

# 拼成横排行图（每 4 字一行）
glyphs = []
for a, b in cells:
    c = JG.crop_glyph(s[a:b, :])
    if c is None or c.shape[0] < 30 or c.shape[1] < 20:
        continue
    glyphs.append(c)
print("可用字格: %d" % len(glyphs))


def to_line(gs, size=48, gap=8):
    tiles = []
    for gg in gs:
        h, w = gg.shape
        sc = size / float(h)
        t = cv2.resize(gg, (max(6, int(round(w * sc))), size),
                       interpolation=cv2.INTER_AREA)
        canvas = np.full((size + 2 * gap, t.shape[1] + 2 * gap), 255, np.uint8)
        canvas[gap:gap + size, gap:gap + t.shape[1]] = t
        tiles.append(canvas)
    return np.hstack(tiles) if tiles else None


os.makedirs(OUT, exist_ok=True)
lines = []
for i in range(0, len(glyphs), 4):
    im = to_line(glyphs[i:i + 4])
    if im is not None:
        lines.append(im)
if lines:
    wmax = max(l.shape[1] for l in lines)
    canvas = np.full((sum(l.shape[0] for l in lines) + 20 * len(lines),
                      wmax), 255, np.uint8)
    yy = 0
    for l in lines:
        canvas[yy:yy + l.shape[0], :l.shape[1]] = l
        yy += l.shape[0] + 20
    p = os.path.join(OUT, "cells_row.png")
    cv2.imwrite(p, canvas)
    print("-> %s  (%dx%d)" % (p, canvas.shape[1], canvas.shape[0]))
