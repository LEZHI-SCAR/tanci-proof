# -*- coding: utf-8 -*-
"""E-68 探针：测绘《再造天》绘图本的真实栏距 vs find_columns 的检出值。

**为什么要单独探针**（纪律第 1 条：先验证后处理是否改动了输出）：
绘图本 OCR 出来的字完全读不通（字序乱），有两种可能：
  (a) 模型不行；
  (b) **栏切分把本该分开的竖列合并了**，于是「一栏」里混进 6~7 个竖列，
      字格对齐再按行内切 ⇒ 必然乱。
必须先量出「真值栏距」，再判定是哪一种。

方法：
  1. 取右半页版框内一条带；
  2. 列投影 + 滑动平滑 ⇒ 找**字列间空白**（真值栏界）；
  3. 用自相关（ACF）估字距；
  4. 与 find_columns 实际返回的栏边界对比。
"""
import sys, os, json
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import book_registry as REG
import bookkit
import ocr_tyh_jie_mp as M

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    spec = [s for s, _ in REG.build_registry() if s.name == "zaizaotian_sh"][0]
    src = M.make_source(spec)
    files = src.list_files()
    png = os.path.join(BASE, "work", "tmp_sh", "probe_s%03d.png" % int(scale * 100))
    os.makedirs(os.path.dirname(png), exist_ok=True)
    if not os.path.exists(png):
        src.render(files[0], 2, png, scale=scale)
    g = np.array(Image.open(png).convert("L"))
    H, W = g.shape
    print("render scale=%.1f  page=%dx%d" % (scale, W, H))

    # --- 取右半页（图中文字最密的一侧）---
    half = g[:, W // 2:]
    top, bottom, left, right = M.find_frame(half)
    print("half frame:", (top, bottom, left, right), "halfW", half.shape[1])
    band = half[top:bottom + 1, left:right + 1]
    prof = (band < M.INK).sum(axis=0).astype(float)
    sm = np.convolve(prof, np.ones(9) / 9.0, mode="same")

    # --- 真值栏界：列投影的局部极小（空白间隙）---
    valleys = M.find_valleys(sm)
    gaps = [b - a for a, b in zip(valleys[:-1], valleys[1:])]
    gaps = [x for x in gaps if x > 8]
    gaps_sorted = sorted(gaps)
    print("valleys: %d  gap 中位=%s  最小10个=%s"
          % (len(valleys),
             int(np.median(gaps)) if gaps else None,
             gaps_sorted[:10]))

    # --- 字距（ACF）---
    s0 = band[29:-24, :] if band.shape[0] > 80 else band
    W0 = s0.shape[1]
    w = int(W0 * 0.8)
    x_ = (W0 - w) // 2
    pitch = M.JG.est_pitch_acf(M.JG._profile(s0[:, x_:x_ + w]))
    print("bandW=%d  ACF字距=%s  字距/栏宽比=%s"
          % (W0, pitch, round(pitch / W0, 4) if pitch else None))

    # --- find_columns 实际返回 ---
    cols = M.find_columns(half, (top, bottom, left, right))
    print("find_columns -> %d 栏" % len(cols))
    if len(cols) > 1:
        b = [(c[0], c[1]) for c in cols]
        w_list = [y - x for x, y in b]
        print("  栏宽:", w_list)
        print("  栏起点:", [x for x, _ in b])

    # --- 真相：对半页做投影，看「白缝」在哪 ---
    #  栏界应当落在投影低谷（墨量少）处
    lows = [(x, int(sm[x])) for x in range(len(sm)) if sm[x] < np.percentile(sm, 25)]
    print("低墨列数 %d (占 %d 列)" % (len(lows), len(sm)))

if __name__ == "__main__":
    main()
