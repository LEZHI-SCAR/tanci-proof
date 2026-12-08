# -*- coding: utf-8 -*-
"""《天雨花》刻本竖排：**等距网格 + 逐格局部修正**的字格切分。

为什么需要这个
--------------
刻本竖排栏内文字**连笔严重**：实测一栏 3451px 只有 12 个墨迹簇，
其中多个宽达 735/881px（多个字粘连）。
所以：
  * 用墨迹簇间距估字距 -> 失败（簇间距不代表字距）
  * 用纵向投影找字间隙 -> 漏检一半（连笔处无间隙）
  * 用投影局部极大找字心 -> 只找到 16/26

可行的办法：**利用版式的严格等距性**
----------------------------------
刻本每栏的字是**等距排列**的（字心间距恒定）。
于是：
  1. 估计每栏的字数 N（枚举 18-32）
  2. 对每个 N，枚举相位（0..pitch），用「投影低谷得分」评估
  3. 取最优 (N, phase)
  4. **逐格局部修正**：在等距网格的每个格内，
     允许切点在 [grid±0.35*pitch] 范围内自由滑动，
     选使该格内「两侧墨量最小」的位置（即落在真正的字间空隙）

第 4 步是关键：全局网格定大框架，局部修正吃掉连笔造成的偏差。
"""
import math
import os, sys
import numpy as np
import cv2

INK = 150


def _profile(strip):
    """纵向墨量投影。"""
    return (strip < INK).sum(axis=1).astype(float)


def grid_score(prof, N, pitch, phase):
    """给定字数与相位的得分：切点处墨量越低越好。"""
    H = len(prof)
    tot = 0.0
    for i in range(1, N):
        y = int(phase + i * pitch)
        if 0 <= y < H:
            tot += prof[max(0, y - 5):y + 6].mean()
    return tot / max(1, N - 1)


def est_pitch_acf(prof, lo=60, hi=520):
    """**自相关**定字距（比 FFT 稳）。

    ★ E-61 诊断（2026-11-10）：原 `est_pitch_fft` 在刻本上**系统性偏大近一倍**
      （实测同一页 10 栏：FFT 给出 246/313/345/…，而真实 pitch ≈ 150）
      ⇒ N 被估成 9~13（真实 23）⇒ 每格挤 2 字 ⇒ 识别全是乱码
      （与排印本的 4-gram 覆盖率中位 **0.0000**）。

    原因：连笔使墨迹簇合并，FFT 主峰落在 2×pitch 的倍频上。
    自相关对「周期 = pitch」的信号在**基频**处就有峰，且对噪声/直流不敏感。

    实现：proj = prof - mean；ACF(lag) = Σ proj[i]·proj[i+lag]（归一化）；
          取 [lo, hi] 内的最大值所在 lag。
    """
    x = np.asarray(prof, dtype=float)
    n = len(x)
    if n < 4 * lo:
        return None
    x = x - x.mean()
    var = float((x * x).sum())
    if var <= 0:
        return None
    max_lag = min(n - 1, hi)
    acf = {}
    for lag in range(lo, max_lag + 1):
        acf[lag] = float((x[:-lag] * x[lag:]).sum()) / var
    # 局部极大
    peaks = [lag for lag in range(lo + 1, max_lag)
             if acf[lag] >= acf[lag - 1] and acf[lag] > acf[lag + 1]]
    if not peaks:
        return None
    mx = max(acf[p] for p in peaks)
    # ★ 取**最小的强峰**（基频优先）——周期信号在 2×pitch、3×pitch 处同样有峰，
    #   直接取全局最大峰会选到倍频（实测栏2/栏3 选到 246 ≈ 2×123 ⇒ 字数少一半）。
    strong = [p for p in peaks if acf[p] >= 0.6 * mx]
    if not strong:                      # mx<0（空白/边缘条带）时 0.6*mx>mx 会滤空
        return None
    return float(min(strong))


def est_pitch_fft(prof):
    """用 FFT 估计字距（字心间距）。

    刻本每栏字是严格等距的，故频谱在 1/pitch 处有明显主峰。
    比「枚举 N 再打分」更稳：后者在多个 N 上得分接近，会选错。
    """
    x = prof.astype(float) - prof.mean()
    n = len(x)
    if n < 64:
        return None
    f = np.fft.rfft(x, 2 * n)
    freqs = np.fft.rfftfreq(2 * n)
    mag = np.abs(f)
    # 字距范围：刻本实测 200-400px
    lo_f, hi_f = 1.0 / 450.0, 1.0 / 180.0
    band = (freqs >= lo_f) & (freqs <= hi_f)
    if not band.any():
        return None
    idx = np.where(band)[0]
    k = idx[np.argmax(mag[idx])]
    if freqs[k] <= 0:
        return None
    return 1.0 / freqs[k]


def find_best_grid(strip, n_range=None, phase_step=2, pitch_ref=None,
                   abs_lo=None, abs_hi=None):
    """在整栏内搜索最优 (字数, 相位)。返回 (N, pitch, phase, score)。

    刻本实测（scale 1.0）：栏内文字区约 3400px，**每栏 20~24 字**，pitch ≈ 145~160px。

    ★ E-61 修正（2026-11-10）：
      原实现用 `est_pitch_fft` 派生的 `n0±2` 作为枚举窗口（实际锁在 11~15），
      而**真实字数是 20~24** ⇒ 每格挤 2 字 ⇒ 识别全乱（4-gram 覆盖 0.0000）。
      ⇒ 改为：① **自相关**定 pitch（抗连笔的倍频）；② N 枚举窗口**放宽**
        （pitch 的 ±30%，且不少于 ±3）；③ 相位全范围枚举。

    ★ E-68 修正（2026-11-10 晚，《再造天》石印绘图本）：
      字高硬约束里有**绝对下限 60px**（`max(60.0, 0.30×W)`）。绘图本正文是
      小字密排（scale 3.0 下栏宽 ~70px、**字距真值 ~48px**，FFT 主周期 49.7
      实测）⇒ 48 < 60 ⇒ 真值 N 全部被跳过 ⇒ 只剩 N∈[25,34] 的大格子
      ⇒ 每格挤 1.5~2 字 ⇒ 识别乱码。
      ⇒ 新增 `abs_lo/abs_hi` 参数：**默认 None = 旧行为**（60 / 600 绝对限），
        小字书由调用方显式传低值。刻本零影响。
    """
    prof = _profile(strip)
    H = len(prof)
    if H < 100:
        return None

    p_ref = pitch_ref if pitch_ref else est_pitch_acf(prof)
    if n_range is None:
        p0 = p_ref
        if p0 is None:
            p0 = est_pitch_fft(prof)
        if p0:
            n0 = int(round(H / p0))
            # ★ 放宽：±30% 且至少 ±3 格（连笔/漏字都会让真值偏几格）
            lo_n = max(4, int(n0 * 0.70) - 3)
            hi_n = max(lo_n + 1, int(n0 * 1.30) + 3)
            n_range = range(lo_n, hi_n + 1)
        else:
            n_range = range(12, 34)

    # ★ E-61：加**字高硬约束**（格高 ≈ pitch 不得远离栏宽）
    #   刻本一字的高度与栏宽同量级（实测 栏宽 230px / 字高 123~160px ⇒ 比值 0.53~0.70）
    #   ⇒ 允许 pitch ∈ [0.30×栏宽, 1.20×栏宽]
    #   否则「切点墨量最低」会偏向**大格子**（N 小）——实测栏2/栏3 因此退化成
    #   N=7、格高 389~871px（把整栏切成 7 块）⇒ 识别必然失败。
    #   ★ E-68：绝对下限 60 / 上限 600 改为可传（小字书传低值）。
    W = strip.shape[1] if strip.ndim >= 2 else H
    if abs_lo is None:
        abs_lo = 60.0
    if abs_hi is None:
        abs_hi = 600.0
    lo_p, hi_p = max(abs_lo, 0.30 * W), min(abs_hi, 1.20 * W)

    best = None
    for N in n_range:
        pitch = H / float(N)
        if pitch < lo_p or pitch > hi_p:
            continue
        for phase in range(0, int(pitch), phase_step):
            sc = grid_score(prof, N, pitch, phase)
            # ★ 周期一致性惩罚：pitch 越接近自相关基频越好
            #   （单靠「切点墨量最低」会偏向大格子 ⇒ N 偏小 ⇒ 每格挤字）
            if p_ref:
                sc = sc + 12.0 * abs(math.log(pitch / p_ref))
            if best is None or sc < best[3]:
                best = (N, pitch, phase, sc)
    return best


def refine_cuts(prof, cuts, pitch, win=0.30):
    """逐格局部修正：在每个切点附近滑动，选墨量最低处。

    cuts：初始等距网格的切点列表（含首尾）
    win：相对 pitch 的滑动窗口。★ E-61 由 0.22 放宽到 0.30
         （实测真实 pitch ≈ 123~160px，连笔跨度可达近半字 ⇒ 0.22×pitch 仅 27~35px，
          局部修正不足；0.30 对应 37~48px，仍不会跳到邻格）。
    """
    H = len(prof)
    out = [cuts[0]]
    for c in cuts[1:-1]:
        lo = max(out[-1] + 20, int(c - win * pitch))
        hi = min(H - 20, int(c + win * pitch))
        if hi <= lo:
            out.append(c)
            continue
        seg = prof[lo:hi + 1]
        y = lo + int(np.argmin(seg))
        # 修正幅度过大则保留原值（避免跑到相邻格）
        if abs(y - c) > win * pitch:
            out.append(c)
        else:
            out.append(y)
    out.append(cuts[-1])
    return out


def split_cells(strip, n_range=None, refine=True, pitch_ref=None,
                cell_min=None, abs_lo=None, abs_hi=None):
    """把竖排栏切成字格。返回 [(y0, y1), ...]。

    流程：FFT 定 pitch -> 等距网格 -> 逐格局部修正 -> 过滤异常格

    ★ E-68：`cell_min` 字格高度下限参数化（默认 None = 旧行为 60px）。
    60px 是为刻本设的（刻本字高 200~350px）；石印绘图本正文小字格高仅
    ~48px ⇒ 全部被 60px 下限过滤 ⇒ 只剩畸形大格 ⇒ 识别乱码。
    小字书调用方显式传 `cell_min=30`。
    """
    if cell_min is None:
        cell_min = 60
    best = find_best_grid(strip, n_range, pitch_ref=pitch_ref,
                          abs_lo=abs_lo, abs_hi=abs_hi)
    if best is None:
        return [(0, strip.shape[0])]
    N, pitch, phase, sc = best
    H = strip.shape[0]
    cuts = [int(phase + i * pitch) for i in range(N + 1)]
    cuts[0] = 0
    cuts[-1] = H
    cuts = sorted(set(cuts))
    if refine:
        cuts = refine_cuts(_profile(strip), cuts, pitch)
    cells = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= cell_min:   # ★ E-68：字高下限可传（刻本默认 60 不变）
            cells.append((a, b))
    return cells


def crop_glyph(cell):
    """裁出字形（去横向空白）。"""
    hp = (cell < INK).sum(axis=0)
    nz = np.where(hp > 0)[0]
    if len(nz) == 0:
        return None
    return cell[:, nz[0]:nz[-1] + 1]
