# -*- coding: utf-8 -*-
"""通用竖排栏切分：**等距网格 + 投影一致性搜索**。

思路
----
刻本/石印本的正文栏是等距的（版框内均匀分布），但栏宽不固定
（取决于开本与字号）。因此不能像《天雨花》那样硬编码 pitch。

做法：把半叶宽度 W 划分为 N 栏（N 在合理范围内枚举），
每种划分给出 N-1 条内部界。给每条界一个"对齐分"
= 该位置附近 ±t 范围内的投影谷深度占比。
总分 = 各界对齐分之和 + 内部界位置的均匀性惩罚。

这样：
  * 投影有真实栏谷时（如天雨花刻本的竖线界），高分 N 会赢；
  * 投影平坦时（栏间无空隙），仍能选出最接近等距的划分，
    靠后续"格内切字 + 字格对齐"来修正。
"""
import numpy as np


def _prof(band):
    return band.sum(axis=0).astype(float)


def _smooth(v, k=7):
    if k <= 1:
        return v
    kern = np.ones(k) / float(k)
    return np.convolve(v, kern, mode="same")


def _valley_score(ps, pos, half):
    """pos 处 ±half 内是否有低投影（栏界）。返回 0..1。"""
    n = len(ps)
    lo = max(0, int(pos - half))
    hi = min(n, int(pos + half) + 1)
    if hi <= lo:
        return 0.0
    seg = ps[lo:hi]
    base = ps.mean()
    if base <= 0:
        return 0.0
    # 谷深：区间最小值相对均值的低多少
    return float(np.clip(1.0 - seg.min() / base, 0.0, 1.0))


def find_pitch(prof, n_min=3, n_max=40, tol_ratio=0.30, min_score=0.0):
    """在 [n_min, n_max] 中搜索最佳栏数，返回 (N, pitch, offset, score)。

    评分 = 各内部界处的**绝对谷深之和**。
    绝对分避免"栏数越少得分越高"的偏置；
    同时要求每界都必须是真谷（深度 > 阈值），否则整组否决。
    """
    W = len(prof)
    ps = _smooth(prof, 7)
    base = ps.mean()
    if base <= 0:
        return (0, 0, 0, 0)
    best = None
    for N in range(n_min, n_max + 1):
        pitch = W / float(N)
        if pitch < 12 or pitch > 2000:
            continue
        for k in range(12):
            off = pitch * k / 12.0
            depths = []
            ok = True
            for i in range(1, N):
                pos = off + i * pitch
                if pos >= W:
                    break
                lo = max(1, int(pos - pitch * tol_ratio))
                hi = min(W - 1, int(pos + pitch * tol_ratio) + 1)
                if hi <= lo:
                    continue
                seg = ps[lo:hi]
                depth = 1.0 - seg.min() / base
                if depth < 0.35:      # 这条界不是真谷 -> 该划分不可信
                    ok = False
                    break
                depths.append(depth)
            if not ok or not depths:
                continue
            tot = sum(depths)
            if best is None or tot > best[3]:
                best = (N, pitch, off, tot)
    return best if best else (0, 0, 0, 0)


def valley_pitch(prof, lo=20, hi=400, min_gap=8):
    """用**谷间距众数**估计栏距。

    刻本/石印本的正文栏是等距的，因此列投影里出现的
    一串"深谷"之间的间距会集中在栏距附近（石印本实测 64~70px，
    刻本 280px）。取间距的众数即为栏距。

    比 FFT / 自相关稳健得多：它们对非严格周期的投影不敏感，
    而众数法直接利用了"等距"这个硬约束。

    返回 (pitch, 支持度)；找不到返回 (0, 0)。
    """
    ps = _smooth(prof, 7)
    base = ps.mean()
    if base <= 0:
        return (0, 0)
    thr = ps.mean() * 0.5
    vals = []
    s = None
    for i, v in enumerate(ps <= thr):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= 2:
                vals.append((s + i - 1) // 2)
            s = None
    if s is not None:
        vals.append((s + len(ps) - 1) // 2)
    if len(vals) < 3:
        return (0, 0)
    gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
    gaps = [g for g in gaps if lo <= g <= hi]
    if len(gaps) < 3:
        return (0, 0)
    # 众数（带 ±15% 容差聚类）
    gaps.sort()
    bestp, bestc = 0, 0
    for g0 in gaps:
        c = sum(1 for g in gaps if abs(g - g0) <= g0 * 0.15)
        if c > bestc:
            bestc, bestp = c, g0
    if bestc < 3:
        return (0, 0)
    # 用落在该簇内的间距中位数细化
    members = [g for g in gaps if abs(g - bestp) <= bestp * 0.15]
    return float(np.median(members)), bestc / float(len(gaps))


def split_columns(mask, x0, x1, top, bottom, N=None, pitch=None, offset=None,
                  tol_ratio=0.30, n_min=3, n_max=40):
    """按等距网格切栏，返回 [(xa, xb), ...]（全局 x 坐标）。

    给了 N/pitch 就直接用；否则自动搜索。
    """
    band = mask[top:bottom + 1, x0:x1 + 1]
    if band.size == 0:
        return []
    W = band.shape[1]
    if pitch is None:
        N, pitch, offset, _ = find_pitch(_prof(band), n_min, n_max, tol_ratio)
        if not N:
            return [(x0, x1)]
    ps = _smooth(_prof(band), 7)
    edges = []
    for i in range(N + 1):
        pos = offset + i * pitch
        if i == 0:
            edges.append(0)
        elif i == N:
            edges.append(W - 1)
        else:
            lo = max(1, int(pos - pitch * tol_ratio))
            hi = min(W - 1, int(pos + pitch * tol_ratio) + 1)
            seg = ps[lo:hi]
            edges.append(lo + int(np.argmin(seg)) if hi > lo else int(pos))
    edges = sorted(set([int(e) for e in edges]))
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a >= 8:
            out.append((x0 + a, x0 + b))
    return out
