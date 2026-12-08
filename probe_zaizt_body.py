# -*- coding: utf-8 -*-
"""《再造天》石印本正文页切栏探测：等距网格在石印本上是否可用。"""
import os, sys
import numpy as np
import fitz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_layout as PL
import vcol as VC

PDF = r"D:\文稿夹\新书\再造天\版本二·NLC锦章书局石印本（绘图本）\01_再造天_第一冊.pdf"


def render(d, pno, dpi=400):
    pix = d[pno].get_pixmap(dpi=dpi)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return a[:, :, 0] if a.ndim == 3 else a


if __name__ == "__main__":
    d = fitz.open(PDF)
    for pno in [int(x) for x in sys.argv[1:]] or [6, 9, 14, 18, 22]:
        g = render(d, pno)
        m = PL.binarize(g)
        fr = PL.find_frame(m)
        gut = PL.find_center_gutter(m, fr)
        top, bottom, left, right = fr
        gx = gut[0] if gut else None
        halves = ([(left, gx - 3), (gx + 3, right)] if gx else [(left, right)])
        print("== p%d frame=%s gutter=%s" % (pno, fr, gx))
        for hi, (hx0, hx1) in enumerate(halves):
            band = m[top:bottom + 1, hx0:hx1 + 1]
            if band.size == 0:
                continue
            prof = band.sum(axis=0).astype(float)
            ps = np.convolve(prof, np.ones(7) / 7.0, mode="same")
            # 打印谷
            thr = ps.mean() * 0.5
            vals = []
            s = None
            for i, v in enumerate(ps <= thr):
                if v and s is None:
                    s = i
                elif not v and s is not None:
                    vals.append((s + i - 1) // 2); s = None
            gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
            print("   half%d x=[%d,%d] mean=%.1f nvals=%d gaps=%s"
                  % (hi, hx0, hx1, ps.mean(), len(vals), gaps[:24]))
