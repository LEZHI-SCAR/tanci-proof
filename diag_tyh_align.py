# -*- coding: utf-8 -*-
"""《天雨花》切栏对齐可视化诊断。

目的：把 find_columns 找到的每一栏裁下来拼成一张对照图，
直观确认「网格相位是否对齐到真正的字列」。
"""
import os, sys
import numpy as np
import cv2
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import ocr_tyh_v6 as V6

OD = os.path.join(BASE, "books", "tianyuhua_jie", "probe")


def dump(name, png):
    g = np.array(Image.open(png).convert("L"))
    fr = V6.find_frame(g)
    top, bottom, left, right = fr
    band = g[top:bottom + 1, left:right + 1]
    prof = (band < 150).sum(axis=0)
    ps = np.convolve(prof.astype(float), np.ones(9) / 9.0, mode="same")
    pitch = V6.est_pitch(ps)
    score, lines = V6.best_phase(ps, pitch)
    cols = V6.find_columns(g, fr)

    print("=" * 70)
    print("%s  帧%s 带宽%d  pitch=%.1f  相位得分=%.1f" %
          (name, fr, band.shape[1], pitch, score))
    print("  网格线: %s" % lines)
    print("  栏: %s" % [(a - left, b - left) for a, b, _ in cols])

    # 打印网格线处的墨量，验证是否落在低谷
    print("  网格线墨量: %s" % [int(prof[x]) for x in lines])
    print("  谷值(真实间隙): %s" % __import__("ocr_tyh_v5").find_valleys_low(ps))

    # 拼图：上半 = 整幅缩小 + 网格线；下半 = 逐栏裁剪（转横排）
    vis = cv2.resize(band, None, fx=0.30, fy=0.30, interpolation=cv2.INTER_AREA)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    for x in lines:
        cv2.line(vis, (int(x * 0.30), 0), (int(x * 0.30), vis.shape[0]),
                 (0, 0, 255), 1)
    for a, b, _ in cols:
        cv2.rectangle(vis, (int((a - left) * 0.30), 0),
                      (int((b - left) * 0.30), vis.shape[0]), (0, 180, 0), 1)

    tiles = []
    for i, (a, b, _) in enumerate(cols):
        s = band[:, a - left:b - left]
        if s.size == 0:
            continue
        t = np.rot90(s, 1)                       # 竖排 -> 横排
        t = cv2.resize(t, (700, max(1, int(t.shape[0] * 700 / t.shape[1]))),
                       interpolation=cv2.INTER_AREA)
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.putText(t, "c%d" % i, (3, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)
        tiles.append(t)

    wmax = max(t.shape[1] for t in tiles)
    H = sum(t.shape[0] for t in tiles)
    canvas = np.full((H, wmax, 3), 255, np.uint8)
    y = 0
    for t in tiles:
        canvas[y:y + t.shape[0], :t.shape[1]] = t
        y += t.shape[0]

    out = os.path.join(OD, "align_%s.png" % name)
    w = max(vis.shape[1], canvas.shape[1])
    H = vis.shape[0] + canvas.shape[0]
    full = np.full((H, w, 3), 255, np.uint8)
    full[:vis.shape[0], :vis.shape[1]] = vis
    full[vis.shape[0]:, :canvas.shape[1]] = canvas
    cv2.imwrite(out, full)
    print("  -> %s" % out)


if __name__ == "__main__":
    for nm in ["diag_f0_p30", "diag_f0_p3", "diag_f1_p5"]:
        p = os.path.join(OD, nm + ".png")
        if os.path.exists(p):
            dump(nm, p)
