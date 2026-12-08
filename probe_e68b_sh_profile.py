# -*- coding: utf-8 -*-
"""E-68 探针 v2：直接量出绘图本右半页的**文字列投影结构**。

背景：find_columns 在绘图本上返回 5 栏（栏宽 263px），
但 ACF 字距是 86px ⇒ **栏被合并了**（每"栏"里塞了 ~3 个真列）。
真值栏距必须先量出来，才能改阈值。
"""
import sys, os
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import ocr_tyh_jie_mp as M

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    png = os.path.join(BASE, "work", "tmp_sh", "probe_s%03d.png" % int(scale * 100))
    g = np.array(Image.open(png).convert("L"))
    H, W = g.shape
    print("page %dx%d (scale %.1f)" % (W, H, scale))

    right = g[:, W // 2:]
    top, bottom, left, right_e = M.find_frame(right)
    band = right[top:bottom + 1, left:right_e + 1]
    prof = (band < M.INK).sum(axis=0).astype(float)
    print("band", band.shape, "prof max %.0f med %.0f" % (prof.max(), np.median(prof)))

    # 打印投影剖面（每 10px 一点），看「白缝」周期
    print("--- 列投影剖面（每10px）---")
    for x in range(0, len(prof), 10):
        v = prof[x:x+10].mean()
        bar = "#" * int(v / max(1, prof.max()) * 40)
        print("%5d %7.1f %s" % (x, v, bar))

    # 用「低谷分割」估算真列数：低于均值 40% 的连续段 = 列间白缝
    thr = np.median(prof) * 0.45
    gap = prof < thr
    segs = []
    st = None
    for x, b in enumerate(gap):
        if b and st is None:
            st = x
        elif not b and st is not None:
            if x - st >= 3:
                segs.append((st, x, x - st))
            st = None
    if st is not None and len(prof) - st >= 3:
        segs.append((st, len(prof), len(prof) - st))
    print("--- 白缝段（宽>=3px）%d 个 ---" % len(segs))
    widths = [s[2] for s in segs]
    print("缝宽:", widths[:40])
    if len(segs) > 1:
        mids = [(a + b) // 2 for a, b, _ in segs]
        d = [mids[i+1] - mids[i] for i in range(len(mids)-1)]
        print("缝中点间距:", d[:40])
        print("间距中位 = %.1f" % (np.median(d) if d else -1))

if __name__ == "__main__":
    main()
