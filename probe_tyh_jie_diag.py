# -*- coding: utf-8 -*-
"""刻本 OCR 的**分段诊断**探针：定位「每栏只认出 5 个字」的根因。

背景
----
《天雨花》清刻本侧 OCR（books/tianyuhua_jie/ocr/*.json，4,022 页）实测：
  * 4-gram 覆盖率中位 **0.0000**（对排印本全文），60 页中 0 页 > 0.2
  * 平均每栏仅 **5.2 字**（版式应为 13~15 字/栏）
  ⇒ 该 OCR 产物**不可用**，双源对校的前置被阻塞。

本探针逐段打印：
  渲染 → find_frame → find_columns → 每栏 strip → jie_grid.split_cells
  → (N, pitch, 格数, 格高) → 识别文本
并把「切字格拼成的横条」与「整栏原图」各存一张 PNG，供**目视**判读。

用法（环境 B，需要 onnxruntime + PIL + cv2）：
  "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \
      probe_tyh_jie_diag.py --page 50 --scale 1.0
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import jie_grid as JG
import ocr_tyh_jie_mp as OJ

OUT = os.path.join(BASE, "work", "tyh_jie_diag")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", type=int, default=50, help="全局页号（1 起）")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ncol", type=int, default=3, help="详细检查前 N 栏")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    spec = OJ.REG.build_registry()[0][0]
    src = OJ.REG.DjvuSource(spec)
    files = src.list_files()
    # 定位全局页 → (文件, 页内序号)
    g = 0
    target = None
    for fi, f in enumerate(files):
        n = src.count_pages(f)
        for pi in range(n):
            g += 1
            if g == a.page:
                target = (fi, f, pi)
                break
        if target:
            break
    if not target:
        print("★ 页号越界（共 %d 页）" % g)
        return 2
    fi, f, pi = target
    print("全局页 %d → 文件 %s 第 %d 页" % (a.page, os.path.basename(f), pi + 1))

    png = os.path.join(OUT, "page%05d_s%03d.png" % (a.page, int(a.scale * 100)))
    if not os.path.exists(png):
        src.render(files[fi], pi, png, scale=a.scale)
    img = Image.open(png)
    gimg = np.array(img.convert("L"))
    H, W = gimg.shape
    print("渲染尺寸：%d×%d" % (W, H))

    frame = OJ.find_frame(gimg)
    top, bottom, left, right = frame
    print("版框：%s" % (frame,))
    cols = OJ.find_columns(gimg, frame)
    print("切出 %d 栏（栏宽：%s）" % (len(cols), [c[1] - c[0] for c in cols[:12]]))

    # 页内联合投票（与生产同口径）
    cand = []
    for x0, x1, _y in cols:
        strip = gimg[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < OJ.INK).sum() < 200:
            continue
        s0 = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s0.size == 0:
            continue
        W0 = s0.shape[1]; w = int(W0 * 0.8); x_ = (W0 - w) // 2
        p_ = JG.est_pitch_acf(JG._profile(s0[:, x_:x_ + w]))
        if p_ and 0.30 * W0 <= p_ <= 1.20 * W0:
            cand.append(p_)
    pitch_ref = float(np.median(cand)) if len(cand) >= 3 else None
    print("页内 ACF 候选：%s" % ["%.0f" % c for c in sorted(cand)])
    print("页内联合基准 pitch_ref = %s" % ("%.1f" % pitch_ref if pitch_ref else "None"))

    for ci, (x0, x1, _y) in enumerate(cols[:a.ncol]):
        strip = gimg[top:bottom + 1, x0:x1]
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        prof = JG._profile(s)
        pitch0 = JG.est_pitch_fft(prof)
        best = JG.find_best_grid(s, pitch_ref=pitch_ref)
        cells = JG.split_cells(s)
        txt, nch, sc, cellinfo = OJ.recognize_column(s, want_cells=True, pitch_ref=pitch_ref)
        print("\n【栏%d】x=[%d,%d] 宽%d 高%d" % (ci, x0, x1, x1 - x0, s.shape[0]))
        print("   FFT 字距估计：%s" % ("%.1f" % pitch0 if pitch0 else "失败"))
        print("   最优网格 (N,pitch,phase,score)：%s" % (best,))
        print("   切出 %d 格｜格高 %s" % (len(cells), [b - a2 for a2, b in cells][:18]))
        print("   识别（%d 字，均置信 %.2f）：%s" % (nch, sc, txt))
        # 存图：整栏 + 切字横条
        Image.fromarray(s).save(os.path.join(OUT, "p%05d_col%d_strip.png" % (a.page, ci)))
        if cellinfo:
            glyphs = []
            for (a2, b) in cells:
                c = JG.crop_glyph(s[a2:b, :])
                if c is not None and c.shape[0] >= 12 and c.shape[1] >= 6:
                    glyphs.append(c)
            if glyphs:
                line = OJ.to_line_image(glyphs[:12])
                if line is not None:
                    Image.fromarray(line).save(
                        os.path.join(OUT, "p%05d_col%d_cells.png" % (a.page, ci)))
    print("\n图已存：%s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
