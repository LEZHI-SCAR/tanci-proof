# -*- coding: utf-8 -*-
"""E-68 探针 v3：绘图本**真值栏距**测量（FFT / 投影周期性）。

## 已定位的根因（E-68）
绘图本右半页真值 = **13 栏 × 24 字/栏**（由放大图人工读数确认），
栏宽仅 ~100px（scale=3.0）。
而 `ocr_tyh_jie_mp.find_columns` 的栏距筛选是**硬编码** `120 <= g <= 500`
（为榴花梦/天雨花刻本调参：scale 1.0 下栏宽 223–269px）。
⇒ 绘图本真栏宽 100px **落在筛选窗外** ⇒ 退回 `est_pitch` 估出 263px
⇒ 每"栏"塞进 ~2.6 个真列 ⇒ `recognize_column` 的字格对齐把
   **并排的 2~3 个字切进同一格** ⇒ 识别结果字序完全乱。

**这是后处理（栏切分）的问题，不是模型能力问题。**

## 本探针的目的
在动手改阈值之前，先用**两条独立方法**量出真值栏距，确保不是拍脑袋：
  (a) FFT：列投影的周期性（主频 → 栏距）；
  (b) 版框去除 + 投影低谷：直接找列间白缝的间距。

两条方法结论一致才动手（纪律：结论要有独立证据）。
"""
import sys, os
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import ocr_tyh_jie_mp as M


def remove_frame_lines(prof, frame, tol=3):
    """从列投影里剔除版框竖线的贡献（版框处投影≈满高）。"""
    p = prof.copy().astype(float)
    H = p.max()
    idx = np.where(p > H * 0.95)[0]
    groups = []
    for x in idx:
        if groups and x - groups[-1][-1] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    for g in groups:
        p[g[0]:g[-1] + 1] = np.nan
    return p, [sum(g) // len(g) for g in groups]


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
    p2, vlines = remove_frame_lines(prof, (top, bottom, left, right_e))
    print("band=%s  版框竖线 x=%s" % (band.shape, vlines))

    ok = ~np.isnan(p2)
    xs = np.where(ok)[0]
    pv = p2[ok]
    pv = pv - pv.mean()

    # ---- (a) FFT 主频 ----
    n = len(pv)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(pv * win))
    freqs = np.fft.rfftfreq(n, d=1.0)
    # 只看 60..400 px 周期范围（排除整体趋势与噪声）
    mask = (freqs > 1 / 400) & (freqs < 1 / 60)
    if mask.any():
        idx = np.argsort(spec[mask])[::-1][:8]
        ff = freqs[mask][idx]
        ss = spec[mask][idx]
        print("--- FFT 主频 Top8 (周期px, 幅值) ---")
        for f, s in zip(ff, ss):
            print("   %7.1f  %12.0f" % (1 / f, s))

    # ---- (b) 版框内的白缝低谷 ----
    #  文本列之间有窄白缝；用局部极小（滑动最小）找
    sm = np.convolve(np.nan_to_num(p2, nan=np.nanmax(p2)), np.ones(5) / 5.0, mode="same")
    base = np.nanmedian(sm)
    lows = []
    i = 1
    while i < len(sm) - 1:
        if sm[i] < base * 0.93:
            lows.append(i)
            i += 4
        else:
            i += 1
    if len(lows) > 2:
        d = np.diff(lows)
        d = d[d > 5]
        print("--- 低谷间距 ---")
        print("   n=%d  中位=%.1f  直方=%s"
              % (len(d), np.median(d),
                 {int(k): int(v) for k, v in zip(*np.unique(np.round(d / 5) * 5, return_counts=True))}))
        print("   间距样本:", d[:40].tolist())


if __name__ == "__main__":
    main()
