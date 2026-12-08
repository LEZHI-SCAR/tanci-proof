# -*- coding: utf-8 -*-
"""验证通用版式解析器：《再造天》石印本。"""
import os, sys
import numpy as np
import fitz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_layout as PL

PDF = r"D:\文稿夹\新书\再造天\版本二·NLC锦章书局石印本（绘图本）\01_再造天_第一冊.pdf"


def render(pdf, pno, dpi=400):
    d = fitz.open(pdf)
    pix = d[pno].get_pixmap(dpi=dpi)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        a = a[:, :, :3]
    return a[:, :, 0]


for pno in [int(x) for x in sys.argv[1:]] or [3]:
    g = render(PDF, pno)
    m = PL.binarize(g)
    fr = PL.find_frame(m)
    gut = PL.find_center_gutter(m, fr)
    print("== page", pno, g.shape, "frame", fr, "gutter", gut)
    top, bottom, left, right = fr
    # 切成两半
    if gut:
        gx = gut[0] if isinstance(gut, (list, tuple)) else gut
        halves = [(left, gx - 3), (gx + 3, right)]
    else:
        halves = [(left, right)]
    for hi, (hx0, hx1) in enumerate(halves):
        cols = PL.split_columns(m, hx0, hx1, top, bottom)
        print("  half%d x=[%d,%d] cols=%d" % (hi, hx0, hx1, len(cols)))
        for a, b in cols:
            prof = PL.column_profile(m, a, b, top, bottom)
            nz = np.where(prof > 0)[0]
            cover = len(nz) / float(bottom - top + 1) if len(nz) else 0
            ban = PL.is_banxin_column(m, a, b, top, bottom)
            print("     x=%-5d..%-5d w=%-4d cover=%.2f banxin=%s"
                  % (a, b, b - a + 1, cover, ban))
