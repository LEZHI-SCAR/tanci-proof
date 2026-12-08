# -*- coding: utf-8 -*-
"""探测：强谷检测（栏界），用间距一致性 + 拟合来过滤字内谷。"""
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
    return a[:, :, 0] if a.ndim == 3 else a


def strong_valleys(ps, ratio=0.45, min_width=4):
    """投影谷：低于均值的 ratio 倍。返回 [(pos, depth)]。"""
    thr = ps.mean() * ratio
    low = ps <= thr
    out = []
    s = None
    for i, v in enumerate(low):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append(((s + i - 1) // 2, s, i - 1))
            s = None
    if s is not None:
        out.append(((s + len(low) - 1) // 2, s, len(low) - 1))
    return [(p, a, b) for p, a, b in out if b - a + 1 >= min_width]


def fit_equidistant(vals, max_dev=0.28):
    """从谷序列中找出等距子集（RANSAC 风格）。返回 (pitch, offset, inliers)。"""
    if len(vals) < 3:
        return 0, 0, []
    pts = [v[0] for v in vals]
    best = (0, 0, [])
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            d = pts[j] - pts[i]
            if d < 30:
                continue
            # 用 [i, j] 之间的子集估计真实 pitch：尝试所有中间配对
            for k in range(i + 1, j):
                dd = pts[k] - pts[i]
                if dd < 30:
                    continue
                pitch = dd
                # 以 (i, j) 为前两个锚点，k 为第三个
                cnt = sum(1 for p in pts
                          if min(abs(p - (pts[i] + m * pitch)) for m in range(0, 30)) <= pitch * max_dev)
                if cnt > best[2].__len__() and cnt >= 4:
                    best = (pitch, pts[i], [p for p in pts
                                            if min(abs(p - (pts[i] + m * pitch)) for m in range(0, 30)) <= pitch * max_dev])
    return best


if __name__ == "__main__":
    for pno in [int(x) for x in sys.argv[1:]] or [3]:
        g = render(PDF, pno)
        m = PL.binarize(g)
        fr = PL.find_frame(m)
        gut = PL.find_center_gutter(m, fr)
        top, bottom, left, right = fr
        gx = gut[0] if gut else None
        print("== page", pno, "frame", fr, "gutter", gx)
        halves = ([(left, gx - 3), (gx + 3, right)] if gx else [(left, right)])
        for hi, (hx0, hx1) in enumerate(halves):
            band = m[top:bottom + 1, hx0:hx1 + 1]
            prof = band.sum(axis=0).astype(float)
            ps = np.convolve(prof, np.ones(7) / 7.0, mode="same")
            vals = strong_valleys(ps, 0.45)
            pitch, off, inl = fit_equidistant(vals)
            print("  half%d x=[%d,%d] nvals=%d pitch=%.1f off=%d inliers=%d"
                  % (hi, hx0, hx1, len(vals), pitch, off, len(inl)))
            if inl:
                print("    inliers:", inl[:30])
