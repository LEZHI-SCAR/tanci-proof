# -*- coding: utf-8 -*-
"""《再造天》石印本版式探测：对开双半叶 + 中缝版心。

要点：
  * 一张 PDF 图 = 一个**对开页**（左右两个半叶），中缝是版心
  * 每半叶各有 10 栏正文（竖排）
  * 版心含：书名（右半叶）/ 目录（左半叶）/ 页码
"""
import os, sys
import numpy as np
import fitz
from PIL import Image

PDF = r"D:\文稿夹\新书\再造天\版本二·NLC锦章书局石印本（绘图本）\01_再造天_第一冊.pdf"
INK = 200


def render(pdf, pno, dpi=400):
    d = fitz.open(pdf)
    pg = d[pno]
    pix = pg.get_pixmap(dpi=dpi)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n)
    if pix.n == 4:
        a = a[:, :, :3]
    return a[:, :, 0] if a.ndim == 3 else a


def frame_of(g):
    """找版框：上下横贯线 + 左右竖线。"""
    H, W = g.shape
    # 局部背景归一：减去 51x51 的盒式滤波均值，压制底纹与污渍
    import cv2
    bg = cv2.blur(g.astype(np.float32), (51, 51))
    d = (bg - g.astype(np.float32))
    ink = d > 55
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    def group(v, gap=8):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= gap:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rg = group(np.where(rows > W * 0.35)[0])
    cg = group(np.where(cols > H * 0.35)[0])
    print("  rows groups:", [(int(g[0]), int(g[-1]), len(g)) for g in rg])
    print("  cols groups:", [(int(g[0]), int(g[-1]), len(g)) for g in cg])
    return rg, cg


if __name__ == "__main__":
    for pno in [int(x) for x in sys.argv[1:]] or [3]:
        g = render(PDF, pno)
        H, W = g.shape
        print("== page", pno, g.shape)
        frame_of(g)
