# -*- coding: utf-8 -*-
"""探测：用自相关估计半叶栏距，并做峰谷对齐切栏。"""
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


def autocorr_pitch(prof, pmin=20, pmax=400):
    """列投影的自相关 -> 栏距（pitch）。"""
    x = prof.astype(float)
    x = x - x.mean()
    n = len(x)
    F = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(F * np.conj(F))[:n]
    ac = ac / (ac[0] + 1e-9)
    band = np.zeros(n)
    band[pmin:pmax] = ac[pmin:pmax]
    # 取局部极大
    best = 0
    bestv = 0
    for i in range(pmin + 1, pmax):
        if band[i] >= band[i - 1] and band[i] >= band[i + 1] and band[i] > bestv:
            bestv = band[i]; best = i
    return best, bestv


def split_by_pitch(mask, x0, x1, top, bottom, pitch):
    """按 pitch 等距切栏，再用投影谷微调每条界。"""
    band = mask[top:bottom + 1, x0:x1 + 1]
    prof = band.sum(axis=0).astype(float)
    ps = np.convolve(prof, np.ones(9) / 9.0, mode="same")
    n = len(ps)
    edges = [0]
    for i in range(int(pitch), n, int(pitch)):
        # 在 +-pitch*0.3 内找谷
        lo = max(1, i - int(pitch * 0.3))
        hi = min(n, i + int(pitch * 0.3))
        seg = ps[lo:hi]
        edges.append(lo + int(np.argmin(seg)))
    edges.append(n)
    edges = sorted(set(edges))
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a >= 10:
            out.append((x0 + a, x0 + b - 1))
    return out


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
            p, v = autocorr_pitch(prof)
            cols = split_by_pitch(m, hx0, hx1, top, bottom, p) if p else []
            print("  half%d x=[%d,%d] pitch=%d(ac=%.2f) cols=%d"
                  % (hi, hx0, hx1, p, v, len(cols)))
            print("   ", [(a, b) for a, b in cols[:25]])
