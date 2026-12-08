# -*- coding: utf-8 -*-
"""诊断《天雨花》刻本版式：长竖线位置、栏距、正文栏数。

目的
----
1. 找出所有「长竖线」（界栏 / 版框边），看位置是否全书恒定；
2. 估计栏距 pitch（正文栏等距）；
3. 确定正文栏数（左侧版心小字须排除）。
"""
import os, sys, glob
import numpy as np
import cv2
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import book_registry as REG
import ocr_tyh_v5 as V

INK = 150


def long_verticals(gray, top, bottom, left, right, min_frac=0.7):
    """在版框带内找「连续墨迹很长」的列 -> (x, 连续长度, 该列墨量)。"""
    band = gray[top:bottom + 1, left:right + 1]
    H, W = band.shape
    ink = band < INK
    out = []
    x = 0
    W_full = W
    while x < W:
        col = ink[:, x]
        if not col.any():
            x += 1
            continue
        d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        if not len(starts):
            x += 1
            continue
        lens = ends - starts
        k = int(lens.argmax())
        if lens[k] >= H * min_frac:
            # 把相邻同长竖线合并成一条（线宽 1-3px）
            out.append((x + left, int(lens[k]), int(ink[:, x].sum())))
        x += 1
    # 合并相邻
    merged = []
    for x0, L, inkc in out:
        if merged and x0 - merged[-1][0] <= 6:
            merged[-1][1] = max(merged[-1][1], L)
            merged[-1][2] = max(merged[-1][2], inkc)
            merged[-1][3] = x0
        else:
            merged.append([x0, L, inkc, x0])
    return [(m[0], m[1], m[2]) for m in merged]


def main():
    spec = REG.build_registry()[0][0]
    src = REG.DjvuSource(spec)
    files = src.list_files()
    outdir = os.path.join(BASE, "books", "tianyuhua_jie", "probe")
    os.makedirs(outdir, exist_ok=True)

    # 抽样：第一回的第 3/10/30/60 页
    for fidx, pidx in [(0, 3), (0, 10), (0, 30), (0, 60), (1, 5), (2, 8)]:
        f = files[fidx]
        png = os.path.join(outdir, "diag_f%d_p%d.png" % (fidx, pidx))
        if not os.path.exists(png):
            src.render(f, pidx, png, scale=1.0)
        g = np.array(Image.open(png).convert("L"))
        top, bottom, left, right = V.find_frame(g)
        lv = long_verticals(g, top, bottom, left, right)
        band = g[top:bottom + 1, left:right + 1]
        prof = (band < INK).sum(axis=0)
        n = len(prof)
        valleys = V.find_valleys_low(prof)
        print("=" * 78)
        print("f%d p%d  图%s 版框(%d,%d,%d,%d) 带宽%d 版框高%d"
              % (fidx, pidx, g.shape, top, bottom, left, right, n, bottom - top))
        print("  长竖线: %s" % [(x, L) for x, L, _ in lv])
        print("  谷值簇: %s" % valleys)
        # 谷值间距
        if len(valleys) > 1:
            gaps = [b - a for a, b in zip(valleys[:-1], valleys[1:])]
            print("  谷值间距: %s" % gaps)


if __name__ == "__main__":
    main()
